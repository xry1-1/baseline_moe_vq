"""Policy safety tests use hand-checked distances and real bounded memory."""
import sys
import unittest
import json
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experience import ExperienceMemory
from vq_policy import PolicyConfig, VQPolicy


def rewarded_memory():
    memory = ExperienceMemory(32)
    memory.add(torch.tensor([[1., 0.]]).repeat(4, 1),
               torch.tensor([0, 0, 1, 1]), torch.tensor([0., 0., 1., 1.]))
    return memory


class MemoryTests(unittest.TestCase):
    def test_fifo_capacity_and_snapshot_do_not_alias_inputs(self):
        memory = ExperienceMemory(3)
        states = torch.tensor([[1., 0.], [0., 1.], [1., 1.], [-1., 0.]])
        memory.add(states, torch.tensor([0, 1, 2, 3]), torch.arange(4.).float())
        states.zero_()
        snapshot = memory.state_dict()
        self.assertEqual(len(memory), 3)
        self.assertEqual(snapshot['actions'].tolist(), [1, 2, 3])
        self.assertEqual(snapshot['states'].tolist(), [[0., 1.], [1., 1.], [-1., 0.]])
        snapshot['rewards'].zero_()
        self.assertEqual(memory.state_dict()['rewards'].tolist(), [1., 2., 3.])

    def test_query_is_cosine_sorted_and_similarity_bounded(self):
        memory = ExperienceMemory(8)
        memory.add(torch.tensor([[0., 1.], [1., 0.], [2., 0.], [-1., 0.]]),
                   torch.tensor([0, 1, 2, 3]), torch.tensor([9., 2., 4., 8.]))
        result = memory.query(torch.tensor([[1., 0.]]), neighbors=3, min_similarity=.8)
        self.assertEqual(result['actions'].tolist(), [[1, 2, 0]])
        self.assertEqual(result['valid'].tolist(), [[True, True, False]])
        self.assertTrue(torch.equal(result['similarities'], torch.tensor([[1., 1., 0.]])))

    def test_resume_and_reset_are_deterministic_and_do_not_alias(self):
        memory = rewarded_memory()
        restored = ExperienceMemory(32)
        snapshot = memory.state_dict()
        restored.load_state_dict(snapshot)
        snapshot['states'].zero_()
        first = memory.query(torch.tensor([[1., 0.]]))
        second = restored.query(torch.tensor([[1., 0.]]))
        for key in first:
            self.assertTrue(torch.equal(first[key], second[key]), key)
        restored.reset()
        self.assertEqual(len(restored), 0)
        self.assertEqual(restored.query(torch.tensor([[1., 0.]]))['valid'].numel(), 0)

    def test_rejects_invalid_numeric_records_atomically(self):
        memory = rewarded_memory()
        before = memory.state_dict()
        for state, action, reward in [([float('nan'), 0.], 0, 1.),
                                      ([1., 0.], -1, 1.), ([1., 0.], .5, 1.),
                                      ([1., 0.], 0, float('inf'))]:
            with self.assertRaises(ValueError):
                memory.add(state, action, reward)
        self.assertTrue(torch.equal(before['states'], memory.state_dict()['states']))
        corrupted = memory.state_dict()
        corrupted['rewards'][0] = float('nan')
        with self.assertRaises(ValueError):
            memory.load_state_dict(corrupted)
        self.assertTrue(torch.equal(before['rewards'], memory.state_dict()['rewards']))


class PolicyTests(unittest.TestCase):
    def setUp(self):
        self.latents = torch.tensor([[[1., 0.]]]).repeat(2, 40, 1)
        # Distances .04 and .0484: action zero is the uncorrected winner.
        self.codebook = torch.tensor([[.8, 0.], [1.22, 0.]])
        self.mask = torch.ones(2, 40, dtype=torch.bool)

    def test_cold_beta_zero_and_no_support_have_identical_original_logits(self):
        for policy in (VQPolicy(), VQPolicy(PolicyConfig(beta=0), rewarded_memory()),
                       VQPolicy(PolicyConfig(min_support=3), rewarded_memory())):
            indices, diag = policy.select(self.latents, self.codebook, self.mask)
            self.assertTrue(torch.equal(indices, torch.zeros_like(indices)))
            self.assertTrue(torch.equal(diag['adapt_logits'], diag['base_logits']))
            torch.testing.assert_close(diag['base_logits'][0, 0], torch.tensor([-.04, -.0484]))
            self.assertEqual(diag['base_logits'].dtype, torch.float32)
            self.assertEqual(int(diag['changed_mask'].sum()), 0)

    def test_rewards_change_only_capped_patches_per_independent_group(self):
        indices, diag = VQPolicy(memory=rewarded_memory()).select(
            self.latents, self.codebook, self.mask)
        self.assertEqual((indices == 1).sum(1).tolist(), [2, 2])
        self.assertEqual(indices[0, :4].tolist(), [1, 1, 0, 0])
        self.assertTrue(bool((diag['kl'] <= .020001).all()))
        self.assertTrue(torch.equal(diag['indices'], indices))
        self.assertTrue(torch.isfinite(diag['probabilities']).all())
        self.assertTrue(torch.isfinite(diag['log_normalizers']).all())
        torch.testing.assert_close(diag['probabilities'].sum(-1), torch.ones(2, 40))
        self.assertTrue(torch.equal(diag['adapt_logits'][~diag['changed_mask']],
                                    diag['base_logits'][~diag['changed_mask']]))

    def test_retrieval_audit_exposes_q_values_support_and_normalized_advantage(self):
        _, diag = VQPolicy(memory=rewarded_memory()).select(
            self.latents, self.codebook, self.mask)
        self.assertEqual(diag['candidate_actions'][0, 0].tolist(), [0, 1])
        self.assertEqual(diag['candidate_support'][0, 0].tolist(), [2, 2])
        self.assertEqual(diag['candidate_q'][0, 0].tolist(), [0., 1.])
        self.assertEqual(diag['state_values'][0, 0].item(), .5)
        self.assertEqual(diag['neighbor_count'][0, 0].item(), 4)
        self.assertEqual(diag['nearest_similarity'][0, 0].item(), 1.)
        self.assertEqual(diag['normalized_advantages'][0, 0].tolist(), [-1., 1.])
        json.dumps(diag['fallback_reasons'])

    def test_flattened_latents_keep_valid_mask_groups_and_invalid_placeholders(self):
        self.mask[0, 19:] = False
        self.latents[0, 19:] = float('nan')
        policy = VQPolicy(memory=rewarded_memory())
        indices, diag = policy.select(self.latents.reshape(-1, 2), self.codebook, self.mask)
        self.assertEqual(indices.shape, self.mask.shape)
        self.assertEqual((indices[0] == 1).sum().item(), 0)
        self.assertEqual((indices[1] == 1).sum().item(), 2)
        self.assertTrue(bool((indices[~self.mask] == -1).all()))
        self.assertTrue(torch.isfinite(diag['probabilities']).all())

    def test_kl_similarity_distance_and_exact_zero_distance_guards(self):
        cases = [
            (PolicyConfig(max_kl=0), self.codebook),
            (PolicyConfig(min_similarity=1.), torch.tensor([[0., 1.], [0., 1.3]])),
            (PolicyConfig(max_distance_ratio=1.), self.codebook),
            (PolicyConfig(), torch.tensor([[1., 0.], [1.01, 0.]])),
        ]
        for config, codebook in cases:
            indices, diag = VQPolicy(config, rewarded_memory()).select(
                self.latents, codebook, self.mask)
            self.assertTrue(torch.equal(indices, diag['base_indices']))
            self.assertTrue(torch.equal(diag['adapt_logits'], diag['base_logits']))
        orthogonal = self.latents.clone()
        orthogonal[..., :] = torch.tensor([0., 1.])
        _, diag = VQPolicy(memory=rewarded_memory()).select(orthogonal, self.codebook, self.mask)
        self.assertFalse(bool(diag['changed_mask'].any()))

    def test_reference_anchor_does_not_accumulate_and_inputs_remain_immutable(self):
        self.latents.requires_grad_(True)
        self.codebook.requires_grad_(True)
        original_latents = self.latents.detach().clone()
        original_codes = self.codebook.detach().clone()
        policy = VQPolicy(memory=rewarded_memory())
        first, a = policy.select(self.latents, self.codebook, self.mask)
        second, b = policy.select(self.latents, self.codebook, self.mask)
        self.assertTrue(torch.equal(first, second))
        self.assertTrue(torch.equal(a['adapt_logits'], b['adapt_logits']))
        self.assertFalse(a['adapt_logits'].requires_grad)
        self.assertTrue(torch.equal(self.latents, original_latents))
        self.assertTrue(torch.equal(self.codebook, original_codes))
        self.assertIsNone(self.latents.grad)

    def test_masked_reference_matches_source_compact_matrix_rounding_exactly(self):
        generator = torch.Generator().manual_seed(0)
        vectors = torch.randn(3, 4, generator=generator)
        codes = torch.randn(257, 4, generator=generator)
        mask = torch.tensor([True, False, True])
        visible = vectors[mask]
        # Independent source VQVAE expression uses only visible rows. Its GEMM
        # rounding can differ from a larger matrix containing masked placeholders.
        reference = -(visible.square().sum(1, keepdim=True)
                      + codes.square().sum(1).unsqueeze(0) - 2. * visible @ codes.t())
        _, diag = VQPolicy().select(vectors, codes, mask)
        self.assertTrue(torch.equal(diag['base_logits'][mask], reference))

    def test_unseen_actions_have_zero_advantage_and_candidates_are_respected(self):
        memory = ExperienceMemory(16)
        memory.add(torch.tensor([[1., 0.]]).repeat(6, 1),
                   torch.tensor([0, 0, 1, 1, 2, 2]), torch.tensor([0., 0., 1., 1., 100., 100.]))
        codebook = torch.tensor([[.8, 0.], [1.3, 0.], [10., 0.], [1.4, 0.]])
        _, diag = VQPolicy(PolicyConfig(candidates=2, max_kl=10), memory).select(
            self.latents, codebook, self.mask)
        self.assertTrue(bool((diag['advantages'][..., 3] == 0).all()))
        self.assertTrue(bool((diag['adapt_logits'][..., 2] == diag['base_logits'][..., 2]).all()))
        self.assertTrue(bool((diag['adapt_logits'][..., 3] == diag['base_logits'][..., 3]).all()))

    def test_unsupported_winner_and_winner_outside_candidates_fall_back(self):
        for actions, rewards, candidates in [([0, 0, 3, 3], [0., 0., 1., 1.], 4),
                                             ([0, 0, 1, 1, 3, 3], [0., 0., 0., 0., 1., 1.], 2)]:
            memory = ExperienceMemory(16)
            memory.add(torch.tensor([[1., 0.]]).repeat(len(actions), 1), actions, rewards)
            codebook = torch.tensor([[.8, 0.], [1.201, 0.], [1.202, 0.], [9., 0.]])
            indices, diag = VQPolicy(PolicyConfig(candidates=candidates), memory).select(
                self.latents, codebook, self.mask)
            self.assertTrue(torch.equal(indices, diag['base_indices']))
            self.assertTrue(torch.equal(diag['adapt_logits'], diag['base_logits']))

    def test_invalid_config_and_inputs_fail_before_modifying_memory(self):
        for kwargs in ({'tau': 0}, {'neighbors': 0}, {'max_changed_fraction': 1.1},
                       {'min_similarity': 1.1}, {'beta': float('nan')}):
            with self.assertRaises(ValueError):
                PolicyConfig(**kwargs)
        policy = VQPolicy(memory=rewarded_memory())
        with self.assertRaises(ValueError):
            policy.select(self.latents, self.codebook, torch.ones(3, 7))
        with self.assertRaises(ValueError):
            policy.select(self.latents * float('nan'), self.codebook, self.mask)
        self.assertEqual(len(policy.memory), 4)


if __name__ == '__main__':
    unittest.main()
