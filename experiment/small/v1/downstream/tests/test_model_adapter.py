"""Real tiny enhanced encoders preserve quantization, routing and LP transfer."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

import torch

DOWNSTREAM = Path(__file__).resolve().parents[1]
V1 = DOWNSTREAM.parent
sys.path.insert(0, str(V1 / "source"))
sys.path.insert(0, str(DOWNSTREAM / "vendor"))
sys.path.insert(0, str(DOWNSTREAM))

import model_adapter
from moment_base.common import fingerprint, source_manifest
from moment_base.model import configure_linear_probe, transfer_backbone


def tiny_config():
    settings = dict(
        task_name="pre-training", seq_len=512, patch_len=8, patch_stride_len=8,
        transformer_backbone="google/flan-t5-small", transformer_type="encoder_only",
        randomly_initialize_backbone=True, d_model=16,
        transformer_config=dict(d_model=16, d_ff=32, d_kv=8, num_layers=1,
                                num_heads=2, vocab_size=32, dropout_rate=0.,
                                feed_forward_proj="gated-gelu"),
        dropout=0., head_dropout=0., revin_affine=False,
        add_positional_embedding=True, value_embedding_bias=False, orth_gain=None,
        mask_ratio=.3, enable_gradient_checkpointing=False,
        use_moe=True, moe_num_experts=4, moe_top_k=2, moe_aux_loss_coef=.01,
        use_vq=True, vq_latent_dim=4, vq_codebook_size=8,
        vq_commitment_cost=.25, vq_loss_coef=1.)
    return dict(seq_len=512, patch_len=8, patch_stride_len=8, d_model=16,
                vq_pretrain_settings=settings)


class ModelAdapterTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(23)
        self.config = tiny_config()
        self.repo = V1 / "source"

    def test_unpooled_embeddings_retain_vq_and_only_route_valid_patches(self):
        model = model_adapter.build_native(self.repo, self.config, "embedding").eval()
        x = torch.randn(2, 2, 512)
        valid = torch.ones(2, 512, dtype=torch.long)
        valid[:, -16:] = 0
        seen = []
        handle = model.vq_vae.register_forward_hook(lambda _, args, result: seen.append(result.indices.clone()))
        try:
            with torch.no_grad():
                output = model.embed(x_enc=x, input_mask=valid, reduction="none")
        finally:
            handle.remove()
        self.assertEqual(output.embeddings.shape, (2, 2, 64, 16))
        self.assertTrue(torch.isfinite(output.embeddings).all())
        self.assertEqual(len(seen), 1)
        self.assertTrue((seen[0][:, :, :62] >= 0).all())
        self.assertTrue((seen[0][:, :, 62:] == -1).all())
        for layer in model._moe_layers:
            self.assertEqual(layer.last_expert_counts.sum().item(), 2 * 2 * 62 * 2)
        self.assertGreater(output.moe_aux_loss.item(), 0.)
        self.assertTrue(torch.isfinite(output.vq_loss))

    def test_masked_mean_matches_original_embed_pooling_without_changing_source(self):
        before = source_manifest(self.repo / "moment")
        original = deepcopy(self.config)
        model = model_adapter.build_native(self.repo, self.config, "embedding").eval()
        x = torch.randn(2, 2, 512)
        mask = torch.ones(2, 512, dtype=torch.long)
        mask[:, -16:] = 0
        with torch.no_grad():
            states = model.embed(x, input_mask=mask, reduction="none").embeddings
            pooled = model.embed(x, input_mask=mask, reduction="mean").embeddings
        expected = states[:, :, :62].mean(dim=1).mean(dim=1)
        torch.testing.assert_close(pooled, expected, rtol=1e-5, atol=1e-6)
        self.assertEqual(self.config, original)
        self.assertEqual(source_manifest(self.repo / "moment"), before)
        self.assertEqual(model.moment_base_provenance,
                         dict(source_sha256=fingerprint(before), model_config_sha256=fingerprint(self.config)))

    def test_forecast_alias_lp_updates_only_head_and_preserves_vq_buffers(self):
        pretrained = model_adapter.build_native(self.repo, self.config, "reconstruction")
        pretrained.vq_vae.memory_counts[0] = 17
        pretrained.vq_vae.activation_counts[2] = 29
        model = model_adapter.build_native(self.repo, self.config, "forecast", horizon=6)
        transfer_backbone(model, pretrained.state_dict())
        self.assertEqual(tuple(model.head.linear.weight.shape), (6, 64 * 16))
        configure_linear_probe(model)
        self.assertTrue(model.head.training)
        self.assertFalse(model.encoder.training)
        self.assertFalse(model.vq_vae.training)
        self.assertTrue(all(parameter.requires_grad == name.startswith("head.")
                            for name, parameter in model.named_parameters()))
        before = {name: value.clone() for name, value in model.state_dict().items()}
        optimizer = torch.optim.Adam(model.head.parameters(), lr=.001)
        x = torch.randn(2, 1, 512)
        valid = torch.ones(2, 512, dtype=torch.long)
        model.train(True)
        prediction = model.forecast(x_enc=x, input_mask=valid).forecast
        self.assertEqual(prediction.shape, (2, 1, 6))
        prediction.square().mean().backward()
        self.assertTrue(all(parameter.grad is None for name, parameter in model.named_parameters()
                            if not name.startswith("head.")))
        self.assertTrue(all(parameter.grad is not None and torch.isfinite(parameter.grad).all()
                            for parameter in model.head.parameters()))
        optimizer.step()
        after = model.state_dict()
        self.assertTrue(any(not torch.equal(before[name], after[name])
                            for name in before if name.startswith("head.")))
        self.assertTrue(all(torch.equal(before[name], after[name])
                            for name in before if not name.startswith("head.")))
        self.assertEqual(model.vq_vae.memory_counts[0].item(), 17)
        self.assertEqual(model.vq_vae.activation_counts[2].item(), 29)

    def test_strict_transfer_rejects_missing_or_misshaped_vq_without_partial_load(self):
        source = model_adapter.build_native(self.repo, self.config, "reconstruction")
        destination = model_adapter.build_native(self.repo, self.config, "forecast", horizon=6)
        before = {name: value.clone() for name, value in destination.state_dict().items()}
        missing = dict(source.state_dict())
        del missing["vq_vae.memory_counts"]
        with self.assertRaisesRegex(RuntimeError, "Backbone state keys"):
            transfer_backbone(destination, missing)
        wrong_shape = dict(source.state_dict())
        wrong_shape["vq_vae.codebook.weight"] = wrong_shape["vq_vae.codebook.weight"][:3]
        with self.assertRaisesRegex(RuntimeError, "State shape differs"):
            transfer_backbone(destination, wrong_shape)
        self.assertTrue(all(torch.equal(value, destination.state_dict()[name]) for name, value in before.items()))

    def test_factory_rejects_wrong_source_missing_settings_or_bad_horizon(self):
        with self.assertRaises(ValueError):
            model_adapter.build_native(self.repo.parent, self.config, "embedding")
        missing = dict(self.config)
        del missing["vq_pretrain_settings"]
        with self.assertRaises(ValueError):
            model_adapter.build_native(self.repo, missing, "embedding")
        for horizon in (None, 0, True):
            with self.subTest(horizon=horizon), self.assertRaises(ValueError):
                model_adapter.build_native(self.repo, self.config, "forecast", horizon=horizon)


if __name__ == "__main__":
    unittest.main()
