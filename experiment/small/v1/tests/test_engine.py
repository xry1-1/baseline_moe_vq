"""CPU math fixtures for shared-cache training; no remote model or data access."""

from copy import deepcopy
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import torch
from torch import nn

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "source"))
sys.path.insert(0, str(HERE))

import engine


def make_row(identity, points=512, offset=0.0):
    valid = torch.zeros(1, 512, dtype=torch.bool)
    valid[:, :points] = True
    values = (torch.arange(512, dtype=torch.float32) / 512 + offset)[None, :]
    values[~valid] = float("nan")
    return dict(sample_id=identity, x=values, x_valid=valid)


class LinearAuxModel(nn.Module):
    """Real differentiable token means, whose full-batch gradient is hand-checkable."""

    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(1, 1)
        self.codebook = nn.Parameter(torch.tensor(0.2))
        self.commitment = nn.Parameter(torch.tensor(0.3))
        self.router = nn.Parameter(torch.tensor(0.4))
        self.configs = SimpleNamespace(vq_loss_coef=0.7, moe_aux_loss_coef=0.2)
        with torch.no_grad():
            self.linear.weight.fill_(0.6)
            self.linear.bias.fill_(0.1)

    def forward(self, x_enc, input_mask, mask):
        full_valid = input_mask.bool().reshape(-1, 64, 8).all(-1)
        full_visible = mask.bool().reshape(-1, 64, 8).all(-1)
        patch_values = x_enc[:, 0].reshape(-1, 64, 8).mean(-1)
        visible_values = patch_values[full_visible]
        codebook = (visible_values - self.codebook).square().mean()
        commitment = (visible_values - self.commitment).square().mean()
        # This additive token objective tests weighting; the real MoE balance
        # objective is nonlinear in a microbatch's router probabilities.
        moe = (patch_values[full_valid] * self.router).square().mean()
        prediction = self.linear(x_enc.transpose(1, 2)).transpose(1, 2)
        return SimpleNamespace(reconstruction=prediction,
                               vq_loss=codebook + 0.25 * commitment,
                               vq_codebook_loss=codebook,
                               vq_commitment_loss=commitment, moe_aux_loss=moe)


class EngineTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(19)

    def test_should_log_exact_update_boundaries(self):
        for step, expected in [(0, False), (1, False), (99, False), (100, True),
                               (200, True), (999, False), (1000, True),
                               (1100, False), (1999, False), (2000, True),
                               (2100, False), (3000, True)]:
            with self.subTest(step=step):
                self.assertEqual(engine.should_log(step), expected)

    def test_prepare_rows_keeps_partial_observations_and_padding_out_of_targets(self):
        row = make_row("partial", 83)
        original = row["x"].clone()
        x, valid, visible = engine.prepare_rows([row], mask_ratio=0.3, seed=3)
        self.assertEqual((x.shape, valid.shape, visible.shape),
                         ((1, 1, 512), (1, 512), (1, 512)))
        self.assertEqual((x.dtype, valid.dtype, visible.dtype),
                         (torch.float32, torch.bool, torch.bool))
        self.assertEqual(x.device.type, "cpu")
        torch.testing.assert_close(x[0, 0, :83], original[0, :83])
        self.assertTrue((x[0, 0, 83:] == 0).all())
        self.assertTrue(visible[0, 80:83].all())
        self.assertFalse(visible[0, 83:].any())
        self.assertEqual(int((valid & ~visible).sum()), 24)  # 3 of 10 full patches.
        self.assertTrue(torch.isnan(row["x"][0, 83:]).all())

    def test_nondefault_mask_ratio_keeps_ceil_number_of_full_patches(self):
        _, valid, visible = engine.prepare_rows([make_row("ratio", 101)],
                                                mask_ratio=0.8, seed=9)
        self.assertEqual(int((valid & ~visible).sum()), 72)  # 12 full, ceil(2.4) kept.
        self.assertTrue(visible[0, 96:101].all())

    def test_fixed_masks_are_per_identity_and_do_not_advance_train_rng(self):
        rows = [make_row("alpha"), make_row("beta"), make_row("gamma")]
        before = torch.get_rng_state().clone()
        together = engine.prepare_rows(rows, seed=13)[2]
        separate = torch.cat([engine.prepare_rows([row], seed=13)[2] for row in rows])
        reversed_masks = engine.prepare_rows(list(reversed(rows)), seed=13)[2].flip(0)
        self.assertTrue(torch.equal(together, separate))
        self.assertTrue(torch.equal(together, reversed_masks))
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        self.assertFalse(torch.equal(together, engine.prepare_rows(rows, seed=14)[2]))
        engine.prepare_rows(rows)
        self.assertFalse(torch.equal(before, torch.get_rng_state()))

    def test_rejects_wrong_layout_and_nonfinite_observed_values(self):
        bad_shape = make_row("shape")
        bad_shape["x"] = bad_shape["x"].T
        with self.assertRaises(ValueError):
            engine.prepare_rows([bad_shape])
        bad_value = make_row("value")
        bad_value["x"][0, 0] = float("inf")
        with self.assertRaises(ValueError):
            engine.prepare_rows([bad_value])

    def test_micro_accumulation_matches_full_gradient_with_tail_and_auxiliaries(self):
        rows = [make_row(str(i), points, offset=i / 10)
                for i, points in enumerate([512, 400, 136, 83, 264])]
        reference = LinearAuxModel()
        accumulated = deepcopy(reference)
        full_optimizer = torch.optim.SGD(reference.parameters(), lr=0.03)
        micro_optimizer = torch.optim.SGD(accumulated.parameters(), lr=0.03)
        torch.manual_seed(77)
        x, valid, visible = engine.prepare_rows(rows)
        hidden = valid & ~visible
        result = reference(x, valid.long(), visible.long())
        recon = (result.reconstruction[:, 0][hidden] - x[:, 0][hidden]).square().mean()
        objective = recon + 0.7 * result.vq_loss + 0.2 * result.moe_aux_loss
        objective.backward()
        full_optimizer.step()
        torch.manual_seed(77)
        metrics = engine.perform_update(accumulated, micro_optimizer, rows,
                                        micro_batch=2, precision="float32", clip=1000.0)
        for expected, actual in zip(reference.parameters(), accumulated.parameters()):
            torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)
            self.assertTrue(torch.isfinite(actual.grad).all())
            self.assertGreater(float(actual.grad.abs().sum()), 0)
        self.assertAlmostEqual(metrics["loss"], float(objective.detach()), places=6)
        self.assertAlmostEqual(metrics["reconstruction_loss"], float(recon.detach()), places=6)
        self.assertEqual(metrics["hidden_count"], int(hidden.sum()))
        self.assertEqual(metrics["consumed_samples"], 5)
        self.assertTrue(metrics["optimizer_updated"])

    def test_rows_with_no_hidden_targets_are_consumed_without_auxiliary_updates(self):
        model = LinearAuxModel()
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
        original = deepcopy(model.state_dict())
        rows = [make_row("partial", 7), make_row("single_full", 8), make_row("pad", 0)]
        metrics = engine.perform_update(model, optimizer, rows, precision="float32")
        self.assertFalse(metrics["optimizer_updated"])
        self.assertEqual(metrics["hidden_count"], 0)
        self.assertEqual(metrics["consumed_samples"], 3)
        self.assertEqual(optimizer.state, {})
        for key, tensor in model.state_dict().items():
            torch.testing.assert_close(tensor, original[key])

    def test_inactive_rows_do_not_change_active_update(self):
        rows = [make_row("active", 256), make_row("partial", 3)]
        first, second = LinearAuxModel(), LinearAuxModel()
        first_opt = torch.optim.SGD(first.parameters(), lr=0.01)
        second_opt = torch.optim.SGD(second.parameters(), lr=0.01)
        torch.manual_seed(7)
        metrics = engine.perform_update(first, first_opt, rows, precision="float32")
        torch.manual_seed(7)
        engine.perform_update(second, second_opt, rows[:1], precision="float32")
        for actual, expected in zip(first.parameters(), second.parameters()):
            torch.testing.assert_close(actual, expected)
        self.assertEqual(metrics["consumed_samples"], 2)

    def test_nonfinite_gradients_fail_before_step_and_clear_gradients(self):
        class SingularGradient(nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = nn.Parameter(torch.tensor(0.0))

            def forward(self, x_enc, input_mask, mask):
                return SimpleNamespace(reconstruction=x_enc * self.weight.sqrt())

        model = SingularGradient()
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
        with self.assertRaisesRegex(RuntimeError, "non-finite|nonfinite"):
            engine.perform_update(model, optimizer, [make_row("singular")],
                                  precision="float32")
        self.assertEqual(float(model.weight.detach()), 0.0)
        self.assertEqual(optimizer.state, {})
        self.assertIsNone(model.weight.grad)

    def test_evaluation_sums_are_hidden_weighted_and_batch_order_independent(self):
        model = LinearAuxModel().train()
        rows = [make_row("first", 512, 0.1), make_row("second", 96, 1.0)]
        before_rng = torch.get_rng_state().clone()
        together = engine.evaluate_rows(model, rows, precision="float32", seed=13)
        separate = [engine.evaluate_rows(model, [row], precision="float32", seed=13)
                    for row in reversed(rows)]
        self.assertAlmostEqual(together["squared_sum"],
                               sum(item["squared_sum"] for item in separate), places=5)
        self.assertEqual(together["hidden_count"], 176)  # 19*8 + 3*8.
        self.assertEqual(together["consumed_samples"], 2)
        self.assertTrue(model.training)
        self.assertTrue(torch.equal(before_rng, torch.get_rng_state()))
        self.assertTrue(all(parameter.grad is None for parameter in model.parameters()))

    def test_fp16_and_cpu_bf16_are_rejected(self):
        model = LinearAuxModel()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        for precision in ("float16", "bfloat16"):
            with self.subTest(precision=precision), self.assertRaises(ValueError):
                engine.perform_update(model, optimizer, [make_row("precision")],
                                      precision=precision)

    def test_native_t5_input_vq_and_moe_receive_finite_update_gradients(self):
        from moment.models.moment import MOMENT

        self.assertTrue(Path(sys.modules[MOMENT.__module__].__file__).resolve()
                        .is_relative_to(HERE / "source" / "moment"))
        model = MOMENT(dict(
            task_name="pre-training", seq_len=512, patch_len=8, patch_stride_len=8,
            transformer_backbone="t5-small", transformer_type="encoder_only",
            transformer_config=dict(d_model=16, d_ff=32, d_kv=8, num_layers=1,
                                    num_heads=2, vocab_size=32, dropout_rate=0.0,
                                    feed_forward_proj="gated-gelu"),
            randomly_initialize_backbone=True, d_model=16, device="cpu",
            dropout=0.0, orth_gain=None, add_positional_embedding=False,
            mask_ratio=0.3, debug=False, enable_gradient_checkpointing=False,
            use_moe=True, moe_num_experts=4, moe_top_k=2, use_vq=True,
            vq_latent_dim=8, vq_codebook_size=16,
        ))
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
        metrics = engine.perform_update(
            model, optimizer, [make_row("native-first", 512, 0.1),
                               make_row("native-partial", 83, -0.1)],
            micro_batch=1, precision="float32")
        self.assertTrue(metrics["optimizer_updated"])
        self.assertEqual(metrics["hidden_count"], 176)
        self.assertGreater(metrics["vq_loss"], 0)
        self.assertGreater(metrics["moe_aux_loss"], 0)
        for parameter in (model.vq_vae.codebook.weight,
                          model.vq_vae.encoder.weight,
                          model.vq_vae.decoder.weight,
                          model.encoder.block[0].layer[-1].DenseReluDense.router.weight):
            self.assertTrue(torch.isfinite(parameter.grad).all())
            self.assertGreater(float(parameter.grad.abs().sum()), 0)


if __name__ == "__main__":
    unittest.main()
