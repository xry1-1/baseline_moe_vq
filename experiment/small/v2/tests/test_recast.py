"""Check the ReCast equations and latent codebook refresh."""
from math import exp, log
from pathlib import Path
import sys
from unittest import TestCase

import torch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))


class ReCastTests(TestCase):
    def test_reliability_terms_use_pooled_errors_and_all_point_distances(self):
        self.assertTrue((HERE / "recast.py").is_file(), "ReCast update is required")
        from recast import reliability_terms

        previous = torch.tensor([[0.], [5.]], dtype=torch.float64)
        centers = torch.tensor([[1.], [7.]], dtype=torch.float64)
        points = torch.tensor([[0.], [2.], [7.]], dtype=torch.float64)
        terms = reliability_terms(previous, centers, points, torch.tensor([0, 0, 1]))
        eps = 1e-8
        # Residual SSEs: (2, 0). Drift SSEs: (1, 4). L1 sums: (8, 12).
        expected = torch.tensor([
            [1 - exp(2) / (exp(2) + eps), exp(1) / (exp(5) + eps),
             1 - exp(8) / (exp(20) + eps)],
            [1 - exp(0) / (exp(2) + eps), exp(4) / (exp(5) + eps),
             1 - exp(12) / (exp(20) + eps)],
        ], dtype=torch.float64)
        torch.testing.assert_close(terms, expected, rtol=1e-12, atol=1e-14)

    def test_exponential_ratios_stay_finite_when_pooled_exponential_overflows(self):
        from recast import reliability_terms

        previous = torch.tensor([[-3000.], [10.]])
        points = torch.tensor([[-1000.], [1000.], [10.]])
        centers = torch.tensor([[0.], [10.]])
        terms = reliability_terms(previous, centers, points, torch.tensor([0, 0, 1]))
        torch.testing.assert_close(terms, terms.new_tensor([[0., 1., 1.], [1., 0., 1.]]))

    def test_raw_soft_minimum_matches_eq_15(self):
        from recast import fuse_reliability

        scores = torch.tensor([[0.1, 0.6, 0.9], [0.4, 0.4, 0.4]], dtype=torch.float64)
        gamma = 0.2
        expected = torch.tensor([
            -gamma * log(exp(-0.1 / gamma) + exp(-0.6 / gamma) + exp(-0.9 / gamma)),
            0.4 - gamma * log(3),
        ], dtype=torch.float64)
        torch.testing.assert_close(fuse_reliability(scores, gamma), expected)
        torch.testing.assert_close(fuse_reliability(scores, 1e-300), scores[:, 0])

    def test_first_supervised_refresh_initializes_class_means_and_keeps_unseen_codes(self):
        from recast import refresh_codebook

        previous = torch.tensor([[10.], [20.], [30.]], dtype=torch.float32)
        points = torch.tensor([[1.], [3.], [9.]], dtype=torch.float16)
        visits = torch.tensor([0, 0, 5])
        centers, counts = refresh_codebook(previous, points, torch.tensor([0, 0, 1]), visits, gamma=0.1)
        torch.testing.assert_close(centers, torch.tensor([[2.], [9.], [30.]]))
        torch.testing.assert_close(counts, torch.tensor([1, 1, 5]))
        torch.testing.assert_close(previous, torch.tensor([[10.], [20.], [30.]]))
        torch.testing.assert_close(visits, torch.tensor([0, 0, 5]))

    def test_later_refresh_uses_reliability_and_the_new_per_code_visit_count(self):
        from recast import refresh_codebook

        previous = torch.tensor([[0.], [6.]], dtype=torch.float64)
        points = torch.tensor([[2.], [8.]], dtype=torch.float64)
        gamma = 0.1
        centers, counts = refresh_codebook(
            previous, points, torch.tensor([0, 1]), torch.tensor([1, 3]), gamma=gamma,
        )
        rep, drift, energy = 1 - 1 / (1 + 1e-8), exp(4) / (exp(8) + 1e-8), 1 - exp(6) / (exp(12) + 1e-8)
        gate = -gamma * log((exp(-rep / gamma) + exp(-drift / gamma) + exp(-energy / gamma)) / 3)
        expected = previous.new_tensor([[gate], [6 + gate / 2]])
        torch.testing.assert_close(centers, expected)
        torch.testing.assert_close(counts, torch.tensor([2, 4]))

    def test_lloyd_initializes_more_codes_than_points_without_advancing_rng(self):
        from recast import refresh_codebook

        previous = torch.tensor([[40.], [50.], [60.], [70.]])
        points = torch.tensor([[2.], [5.]])
        visits = torch.zeros(4, dtype=torch.long)
        rng = torch.get_rng_state()
        centers, counts = refresh_codebook(previous, points, None, visits, gamma=0.1)
        torch.testing.assert_close(centers[counts > 0].sort(dim=0).values, points)
        torch.testing.assert_close(centers[counts == 0], previous[counts == 0])
        torch.testing.assert_close(counts.sum(), torch.tensor(2))
        torch.testing.assert_close(torch.get_rng_state(), rng)
        repeat, repeat_counts = refresh_codebook(previous, points, None, visits, gamma=0.1)
        torch.testing.assert_close(repeat, centers)
        torch.testing.assert_close(repeat_counts, counts)

    def test_warm_started_lloyd_moves_towards_the_associated_clusters(self):
        from recast import refresh_codebook

        previous = torch.tensor([[10.], [0.]])
        points = torch.tensor([[9.], [9.], [2.], [2.]])
        visits = torch.ones(2, dtype=torch.long)
        centers, counts = refresh_codebook(previous, points, None, visits, gamma=0.4)
        self.assertTrue(9 < float(centers[0, 0]) < 10)
        self.assertTrue(0 < float(centers[1, 0]) < 2)
        torch.testing.assert_close(counts, torch.tensor([2, 2]))

    def test_empty_refresh_keeps_centers_and_visit_counts(self):
        from recast import refresh_codebook

        previous = torch.tensor([[1., 2.], [3., 4.]])
        visits = torch.tensor([0, 2])
        centers, counts = refresh_codebook(previous, previous[:0], None, visits, gamma=0.1)
        torch.testing.assert_close(centers, previous)
        torch.testing.assert_close(counts, visits)
