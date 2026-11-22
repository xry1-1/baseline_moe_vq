"""Check task routing and bounded refresh with a two-dimensional VQ encoder."""
from pathlib import Path
from unittest import TestCase, main
from uuid import uuid4
import sys

import torch


HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE), str(HERE.parent / "v1" / "source")]


class TaskVQTests(TestCase):
    def test_large_bank_search_keeps_global_indices_and_tie_order(self):
        from task_vq import _nearest_codes

        centers = torch.arange(1025, dtype=torch.float32)[:, None]
        points = torch.tensor([[0.], [511.5], [900.], [1024.]])
        self.assertEqual(_nearest_codes(points, centers).tolist(), [0, 511, 900, 1024])

    def make_vq(self, *, reservoir_size=4, extra=False, forecast_size=2):
        from moment.models.layers.vq_vae import VQVAE
        from task_vq import TaskVQ

        original = VQVAE(d_model=2, latent_dim=2, codebook_size=2)
        with torch.no_grad():
            for layer in (original.encoder, original.decoder):
                layer.weight.copy_(torch.eye(2))
                layer.bias.zero_()
            original.codebook.weight.copy_(torch.tensor([[0., 0.], [10., 10.]]))
        specs = {"ucr/example": {"size": 2, "task": "classification"}}
        if extra:
            specs["forecast"] = {"size": forecast_size, "task": "forecast"}
        vq = TaskVQ(original, specs, reservoir_size=reservoir_size)
        self.assertIs(vq.encoder, original.encoder)
        self.assertIs(vq.decoder, original.decoder)
        return vq

    def test_different_row_limits_share_a_bank_and_its_counts(self):
        vq = self.make_vq(extra=True)
        vq.eval()
        vq.route(["forecast", "forecast", "forecast"], code_limits=[1, 2, None])
        x = torch.tensor([[[[9., 9.]]], [[[9., 9.]]], [[[1., 1.]]]])
        vq.begin_memory_collection()
        result = vq(x)
        vq.end_memory_collection()
        self.assertEqual(result.indices.flatten().tolist(), [0, 1, 0])
        self.assertAlmostEqual(result.perplexity.item(), 1.8898816, places=6)
        self.assertEqual(vq.active_codes, 2)

    def test_rejects_invalid_code_limits_and_unknown_bank(self):
        vq = self.make_vq(extra=True)
        for limits in ([], [0], [3], [True]):
            with self.subTest(limits=limits), self.assertRaises(ValueError):
                vq.route(["forecast"], code_limits=limits)
        with self.assertRaisesRegex(ValueError, "Unknown task bank"):
            vq.route(["missing"], code_limits=[1])

    def test_small_refresh_expands_large_bank_a_prefix_at_a_time(self):
        vq = self.make_vq(extra=True, forecast_size=8, reservoir_size=2)
        initial = vq.codebooks["forecast"].clone()
        vq.route(["forecast"], code_limits=[8])
        vq(torch.tensor([[[[2., 2.], [7., 7.]]]]))
        self.assertEqual(vq.refresh()["forecast"]["updated_codes"], 2)
        self.assertTrue(torch.equal(vq.codebooks["forecast"][2:], initial[2:]))
        vq(torch.tensor([[[[15., 15.], [18., 18.]]]]))
        self.assertEqual(vq.refresh()["forecast"]["updated_codes"], 2)
        self.assertFalse(torch.equal(vq.codebooks["forecast"][2:4], initial[2:4]))
        self.assertTrue(torch.equal(vq.codebooks["forecast"][4:], initial[4:]))

    def test_refresh_stays_within_prefixes_seen_during_training(self):
        vq = self.make_vq(extra=True, forecast_size=8)
        initial = vq.codebooks["forecast"].clone()
        x = torch.tensor([[[[2., 2.], [7., 7.]]]])
        vq.eval()
        vq.route(["forecast"], code_limits=[8])
        vq(x)
        vq.train()
        vq.route(["forecast"], code_limits=[1])
        vq(x)
        self.assertEqual(vq.refresh()["forecast"]["updated_codes"], 1)
        self.assertTrue(torch.equal(vq.codebooks["forecast"][1:], initial[1:]))

    def test_labels_do_not_select_forward_codes(self):
        vq = self.make_vq(extra=True)
        vq.eval()
        with torch.no_grad():
            vq.codebooks["forecast"].copy_(torch.tensor([[4., 4.], [8., 8.]]))
        x = torch.tensor([[[[1., 1.], [9., 9.]]], [[[1., 1.], [9., 9.]]]], requires_grad=True)
        valid = torch.tensor([[[True, False]], [[True, True]]])
        vq.route(["ucr/example", "forecast"], torch.tensor([[1, 0], [-1, -1]]))
        first = vq(x, valid)
        vq.route(["ucr/example", "forecast"], torch.tensor([[0, 1], [-1, -1]]))
        second = vq(x, valid)
        self.assertTrue(torch.equal(first.indices, torch.tensor([[[0, -1]], [[0, 1]]])))
        self.assertTrue(torch.equal(first.hidden_states, second.hidden_states))
        self.assertTrue(torch.equal(first.hidden_states, torch.tensor(
            [[[[0., 0.], [9., 9.]]], [[[4., 4.], [8., 8.]]]],
        )))
        (first.hidden_states.sum() + first.loss).backward()
        self.assertIsNotNone(vq.encoder.weight.grad)
        self.assertIsNotNone(vq.decoder.weight.grad)
        self.assertTrue(all(not centers.requires_grad for centers in vq.codebooks.values()))

    def test_refresh_reserves_rare_class_and_does_not_use_eval_tokens(self):
        vq = self.make_vq(reservoir_size=2, extra=True)
        vq.route(["ucr/example"], torch.tensor([[1]]))
        vq(torch.tensor([[[[4., 4.]]]]))
        vq.route(["ucr/example"], torch.zeros((1, 20), dtype=torch.long))
        vq(torch.full((1, 1, 20, 2), 2.))
        vq.eval()
        vq.route(["ucr/example"], torch.ones((1, 20), dtype=torch.long))
        vq(torch.full((1, 1, 20, 2), 999.))
        forecast_before = vq.codebooks["forecast"].clone()
        vq.train()
        summary = vq.refresh()
        self.assertEqual(summary["ucr/example"]["sample_count"], 2)
        low, high = vq.codebooks["ucr/example"][:, 0].tolist()
        self.assertEqual((low, high), (2., 4.))
        self.assertTrue(torch.equal(forecast_before, vq.codebooks["forecast"]))
        snapshot = vq.codebooks["ucr/example"].clone()
        self.assertEqual(vq.refresh()["ucr/example"]["sample_count"], 0)
        self.assertTrue(torch.equal(snapshot, vq.codebooks["ucr/example"]))

    def test_state_dict_resumes_partial_reservoir_exactly(self):
        torch.manual_seed(27)
        vq = self.make_vq(extra=True)
        vq.route(["ucr/example", "forecast"], torch.tensor([[1, 0], [-1, -1]]))
        vq(torch.arange(8.).reshape(2, 1, 2, 2))
        snapshot = {key: value.clone() for key, value in vq.state_dict().items()}
        resumed = self.make_vq(extra=True)
        resumed.load_state_dict(snapshot)
        rng = torch.get_rng_state()
        for module in (vq, resumed):
            torch.set_rng_state(rng)
            module.route(["ucr/example", "forecast"], torch.tensor([[1, 0], [-1, -1]]))
            module(torch.arange(8.).reshape(2, 1, 2, 2) + 8.)
            module.refresh()
        for key, value in vq.state_dict().items():
            with self.subTest(key=key):
                self.assertTrue(torch.equal(value, resumed.state_dict()[key]))

    def test_explicit_final_memory_counts_without_refreshing(self):
        vq = self.make_vq()
        vq.eval()
        vq.route(["ucr/example"], torch.tensor([[0, 1]]))
        x = torch.tensor([[[[1., 1.], [9., 9.]]]])
        vq(x)
        self.assertEqual(vq.active_codes, 0)
        vq.begin_memory_collection()
        vq(x)
        vq.end_memory_collection()
        self.assertEqual(vq.active_codes, 2)
        self.assertEqual(vq.refresh()["ucr/example"]["sample_count"], 0)
        self.assertEqual(vq.active_codes, 2)
        path = HERE / "tests" / f"memory-{uuid4().hex}.pt"
        self.addCleanup(path.unlink, missing_ok=True)
        vq.export_memory(path)
        exported = torch.load(path, weights_only=True)
        bank = exported["banks"]["ucr/example"]
        self.assertEqual(bank["memory_indices"].tolist(), [0, 1])
        self.assertEqual(bank["memory_counts"].tolist(), [1, 1])
        self.assertEqual(bank["refresh_visits"].tolist(), [0, 0])
        self.assertTrue(torch.equal(bank["memory_bank"], torch.tensor([[0., 0.], [10., 10.]])))


if __name__ == "__main__":
    main()
