"""Frozen source VQ and native tiny T5 causality checks, without downloads."""

from copy import deepcopy
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "source"))
sys.path.insert(0, str(ROOT))

from moment.models.layers.vq_vae import VQVAE
from moment.models.moment import MOMENT
from infer.vq_runtime import VQRuntime
from infer.proxy_reward import ProxyConfig, ProxyReward
from infer.vq_policy import PolicyConfig, VQPolicy


class Experiences:
    def __init__(self):
        self.rows = []

    def add(self, state, action, reward):
        self.rows.append((torch.as_tensor(state).detach().clone(), int(action), float(reward)))


class ReferencePolicy:
    """Reference-only policy used to isolate the wrapper's source compatibility."""

    def __init__(self):
        self.config = SimpleNamespace(beta=0.0, tau=1.0)
        self.memory = Experiences()

    def select(self, latents, codebook, valid_mask=None):
        distances = (latents.float().square().sum(-1, keepdim=True)
                     + codebook.float().square().sum(-1)
                     - 2 * latents.float() @ codebook.float().T)
        indices = distances.argmin(-1).masked_fill(~valid_mask, -1)
        return indices, {}


def tiny_model():
    model = MOMENT(dict(
        task_name="pre-training", seq_len=512, patch_len=8, patch_stride_len=8,
        transformer_backbone="t5-small", transformer_type="encoder_only",
        transformer_config=dict(d_model=16, d_ff=32, d_kv=8, num_layers=1,
                                num_heads=2, vocab_size=32, dropout_rate=0.0,
                                feed_forward_proj="gated-gelu"),
        randomly_initialize_backbone=True, d_model=16, device="cpu",
        dropout=0.0, orth_gain=None, add_positional_embedding=False,
        mask_ratio=0.0, debug=False, enable_gradient_checkpointing=False,
        use_moe=True, moe_num_experts=4, moe_top_k=2, use_vq=True,
        vq_latent_dim=8, vq_codebook_size=16,
    ))
    return model.eval().requires_grad_(False)


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(19)

    def test_native_static_and_beta_zero_are_bitwise_equal_and_frozen(self):
        model = tiny_model()
        policy = ReferencePolicy()
        x = torch.randn(2, 1, 512)
        observed = torch.ones(2, 512, dtype=torch.long)
        observed[1, 83:] = 0
        before = {key: value.clone() for key, value in model.state_dict().items()}
        with torch.inference_mode():
            expected = model.reconstruct(x, input_mask=observed).reconstruction
            runtime = VQRuntime(model, policy)
            runtime.mode = "static"
            static = model.reconstruct(x, input_mask=observed).reconstruction
            runtime.mode = "adaptive"
            adapted = model.reconstruct(x, input_mask=observed).reconstruction
        self.assertTrue(torch.equal(expected, static))
        self.assertTrue(torch.equal(expected, adapted))
        self.assertEqual(runtime.last["latents"].shape, (2, 64, 8))
        self.assertEqual(runtime.last["valid_mask"].sum().item(), 74)
        self.assertFalse(runtime.last["latents"].requires_grad)
        for key, value in model.state_dict().items():
            self.assertTrue(torch.equal(value, before[key]), key)
        self.assertTrue(all(parameter.grad is None for parameter in model.parameters()))
        runtime.close()

    def test_forced_code_decodes_with_source_st_and_preserves_hidden_tokens(self):
        quantizer = VQVAE(2, 2, 3).eval().requires_grad_(False)
        with torch.no_grad():
            quantizer.encoder.weight.copy_(torch.eye(2))
            quantizer.encoder.bias.zero_()
            quantizer.decoder.weight.copy_(torch.eye(2))
            quantizer.decoder.bias.zero_()
            quantizer.codebook.weight.copy_(torch.tensor([[0., 0.], [1., 0.], [0., 2.]]))
        original = quantizer.forward
        runtime = VQRuntime(quantizer, ReferencePolicy())
        runtime.forced = {0: 2, 2: 1}
        values = torch.tensor([[[[.1, .1], [.9, .1], [float("nan"), 99.]]]])
        valid = torch.tensor([[[True, True, False]]])
        with torch.inference_mode():
            output = quantizer(values, valid_mask=valid)
        self.assertTrue(torch.equal(output.hidden_states[0, 0, 0], torch.tensor([0., 2.])))
        self.assertTrue(torch.equal(output.hidden_states[0, 0, 1], torch.tensor([1., 0.])))
        self.assertTrue(torch.isnan(output.hidden_states[0, 0, 2, 0]))
        self.assertEqual(output.indices.tolist(), [[[2, 1, -1]]])
        torch.testing.assert_close(runtime.last["base_logits"][0, 0],
                                   torch.tensor([-.02, -.82, -3.62]))
        old = runtime.last
        quantizer(torch.zeros_like(values), valid_mask=valid)
        self.assertIsNot(runtime.last, old)
        self.assertEqual(old["latents"][0, 0].tolist(), [.10000000149011612] * 2)
        runtime.close()
        self.assertEqual(quantizer.forward, original)

    def test_training_or_explicit_collection_cannot_mutate_source_buffers(self):
        quantizer = VQVAE(2, 2, 3).eval().requires_grad_(False)
        runtime = VQRuntime(quantizer, ReferencePolicy())
        quantizer.train()
        with self.assertRaises(RuntimeError):
            quantizer(torch.zeros(1, 2, 2))
        quantizer.eval()
        quantizer._collect_memory = True
        with self.assertRaises(RuntimeError):
            quantizer(torch.zeros(1, 2, 2))
        self.assertEqual(quantizer.activation_counts.sum().item(), 0)
        self.assertEqual(quantizer.memory_counts.sum().item(), 0)
        runtime.close()

    def test_real_memory_policy_changes_only_bounded_source_code_decisions(self):
        quantizer = VQVAE(2, 2, 2).eval().requires_grad_(False)
        with torch.no_grad():
            quantizer.encoder.weight.copy_(torch.eye(2))
            quantizer.encoder.bias.zero_()
            quantizer.decoder.weight.copy_(torch.eye(2))
            quantizer.decoder.bias.zero_()
            quantizer.codebook.weight.copy_(torch.tensor([[-1., 0.], [1., 0.]]))
        policy = VQPolicy(PolicyConfig(min_support=2, min_similarity=.8))
        for _ in range(2):
            policy.memory.add(torch.tensor([.01, 0.]), 0, 1.)
            policy.memory.add(torch.tensor([.01, 0.]), 1, -1.)
        runtime = VQRuntime(quantizer, policy)
        values = torch.tensor([.01, 0.]).expand(1, 64, 2)
        valid = torch.ones(1, 64, dtype=torch.bool)
        output = quantizer(values, valid_mask=valid)
        changed = output.indices != runtime.last["base_indices"]
        self.assertEqual(int(changed.sum()), 3)
        self.assertTrue((output.indices[changed] == 0).all())
        self.assertTrue((output.hidden_states[changed][:, 0] == -1.).all())
        self.assertTrue((output.hidden_states[~changed][:, 0] == 1.).all())
        self.assertTrue(torch.equal(runtime.last["indices"], output.indices))
        runtime.close()

    def test_captured_reference_logits_keep_source_compact_matrix_rounding(self):
        generator = torch.Generator().manual_seed(0)
        vectors = torch.randn(3, 4, generator=generator)
        codes = torch.randn(257, 4, generator=generator)
        mask = torch.tensor([[True, False, True]])
        quantizer = VQVAE(4, 4, 257).eval().requires_grad_(False)
        with torch.no_grad():
            quantizer.encoder.weight.copy_(torch.eye(4))
            quantizer.encoder.bias.zero_()
            quantizer.codebook.weight.copy_(codes)
        visible = vectors[mask[0]]
        reference = -(visible.square().sum(1, keepdim=True)
                      + codes.square().sum(1).unsqueeze(0) - 2. * visible @ codes.t())
        runtime = VQRuntime(quantizer, VQPolicy())
        runtime.mode = "static"
        quantizer(vectors[None], valid_mask=mask)
        self.assertTrue(torch.equal(runtime.last["base_logits"][mask], reference))
        runtime.close()

    def test_static_capture_has_zero_correction_and_complete_audit_fields(self):
        quantizer = VQVAE(2, 2, 3).eval().requires_grad_(False)
        runtime = VQRuntime(quantizer, VQPolicy())
        runtime.mode = "static"
        valid = torch.tensor([[True, False, True]])
        quantizer(torch.zeros(1, 3, 2), valid_mask=valid)
        diagnostics = runtime.last["policy_diagnostics"]
        self.assertTrue(torch.equal(diagnostics["kl"], torch.zeros(1, 3)))
        self.assertTrue(torch.equal(diagnostics["candidate_support"], torch.zeros(1, 3, 3, dtype=torch.long)))
        self.assertTrue(torch.equal(diagnostics["neighbor_count"], torch.zeros(1, 3, dtype=torch.long)))
        self.assertEqual(diagnostics["fallback_reasons"], [[2, 1, 2]])
        self.assertTrue(torch.equal(diagnostics["base_probabilities"], diagnostics["probabilities"]))
        runtime.close()

    def test_proxy_uses_main_canonical_state_and_leaves_main_normalizer_untouched(self):
        main = tiny_model()
        probe = deepcopy(main)
        policy = ReferencePolicy()
        main_runtime = VQRuntime(main, policy)
        probe_runtime = VQRuntime(probe, policy)
        x = (torch.arange(512).float().square() / 1000)[None, None]
        observed = torch.ones(1, 512, dtype=torch.bool)
        with torch.inference_mode():
            main.reconstruct(x, input_mask=observed)
        canonical = main_runtime.last
        mean, stdev = main.normalizer.mean.clone(), main.normalizer.stdev.clone()
        frozen = {key: value.clone() for key, value in probe.state_dict().items()}
        proxy = ProxyReward(probe, probe_runtime, policy, ProxyConfig(seed=7))
        summary = proxy.observe(x, observed, canonical=canonical)
        self.assertGreater(summary["experiences"], 0)
        patch = summary["probes"][0]["patch"]
        self.assertTrue(all(torch.equal(state, canonical["latents"][0, patch].cpu())
                            for state, _, _ in policy.memory.rows))
        self.assertFalse(torch.equal(probe_runtime.last["latents"][0, patch],
                                     canonical["latents"][0, patch]))
        self.assertTrue(torch.equal(main.normalizer.mean, mean))
        self.assertTrue(torch.equal(main.normalizer.stdev, stdev))
        self.assertIsNone(probe_runtime.forced)
        for key, value in probe.state_dict().items():
            self.assertTrue(torch.equal(value, frozen[key]), key)
        self.assertTrue(all(parameter.grad is None for parameter in probe.parameters()))
        main_runtime.close()
        probe_runtime.close()

    def test_proxy_hidden_values_do_not_affect_reward_and_rng_resume(self):
        main = tiny_model()
        probes = [deepcopy(main), deepcopy(main)]
        policy = ReferencePolicy()
        main_runtime = VQRuntime(main, policy)
        x = torch.randn(1, 1, 512)
        observed = torch.ones(1, 512, dtype=torch.bool)
        observed[:, 400:] = False
        clean = x.masked_fill(~observed[:, None], 0)
        with torch.inference_mode():
            main.reconstruct(clean, input_mask=observed)
        canonical = main_runtime.last
        runtimes = [VQRuntime(model, ReferencePolicy()) for model in probes]
        proxies = [ProxyReward(model, runtime, runtime.policy, ProxyConfig(seed=31))
                   for model, runtime in zip(probes, runtimes)]
        proxies[0].observe(x, observed, canonical=canonical)
        proxies[1].load_state_dict(proxies[0].state_dict())
        altered = x.clone()
        altered[:, :, 400:] = float("nan")
        first = proxies[0].observe(x, observed, canonical=canonical)
        second = proxies[1].observe(altered, observed, canonical=canonical)
        self.assertEqual(first, second)
        self.assertTrue(all(-1 <= reward <= 1 for _, _, reward in runtimes[0].policy.memory.rows))
        main_runtime.close()
        for runtime in runtimes:
            runtime.close()


if __name__ == "__main__":
    unittest.main()
