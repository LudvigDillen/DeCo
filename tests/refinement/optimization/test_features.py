import unittest

import torch

from depth_refinement.optimization.features import (
    PerImageFeatureDepth,
    resample_correction,
    whiten_features,
)
from depth_refinement.optimization.optimizer import FeatureDepthOptimizationResult


def _features(channels=6, height=5, width=7, seed=0):
    generator = torch.Generator().manual_seed(seed)
    mixing = torch.randn((channels, channels), generator=generator)
    scales = torch.logspace(0, -2, channels)[:, None]
    signal = torch.randn((channels, height * width), generator=generator) * scales
    return (mixing @ signal + 3.0).reshape(channels, height, width)  # correlated, offset


class WhitenFeaturesTest(unittest.TestCase):
    def test_whitened_features_have_zero_mean_and_identity_covariance(self):
        whitened = whiten_features(_features(), rank=6, eigenvalue_floor=0.0)
        flat = whitened.reshape(6, -1).double()

        torch.testing.assert_close(flat.mean(dim=1), torch.zeros(6, dtype=torch.float64), atol=1e-5, rtol=0)
        torch.testing.assert_close(flat @ flat.T / flat.shape[1], torch.eye(6, dtype=torch.float64), atol=1e-4, rtol=0)

    def test_rank_cap_and_eigenvalue_floor_drop_directions(self):
        self.assertEqual(whiten_features(_features(), rank=3, eigenvalue_floor=0.0).shape, (3, 5, 7))
        rank_deficient = _features().clone()
        rank_deficient[5] = rank_deficient[4]
        self.assertEqual(whiten_features(rank_deficient, rank=6, eigenvalue_floor=1e-9).shape[0], 5)

    def test_variance_fraction_keeps_fewest_directions_reaching_it(self):
        features = _features()
        flat = features.reshape(6, -1).double()
        centered = flat - flat.mean(dim=1, keepdim=True)
        eigenvalues = torch.linalg.eigvalsh(centered @ centered.T).flip(0)
        explained = eigenvalues.cumsum(0) / eigenvalues.sum()
        fraction = float(explained[1] + explained[2]) / 2  # between 2 and 3 directions

        self.assertEqual(whiten_features(features, rank=6, eigenvalue_floor=0.0,
                                         variance_fraction=fraction).shape[0], 3)
        self.assertEqual(whiten_features(features, rank=2, eigenvalue_floor=0.0,
                                         variance_fraction=fraction).shape[0], 2)
        self.assertEqual(whiten_features(features, rank=6, eigenvalue_floor=0.0,
                                         variance_fraction=1.0).shape[0], 6)


class PerImageFeatureDepthTest(unittest.TestCase):
    def setUp(self):
        self.model = PerImageFeatureDepth([
            whiten_features(_features(seed=seed), rank=4, eigenvalue_floor=0.0) for seed in (0, 1)
        ])
        self.base = torch.full((2, 10, 14), 2.0)
        self.valid = torch.ones((2, 10, 14), dtype=torch.bool)
        self.valid[0, 0, 0] = False

    def test_starts_at_identity_and_masks_invalid_pixels(self):
        refined = self.model.refine(self.base, self.valid).detach()

        torch.testing.assert_close(refined[self.valid], self.base[self.valid])
        self.assertEqual(float(refined[0, 0, 0]), 0.0)
        self.assertEqual(float(self.model.identity_penalty()), 0.0)

    def test_identity_penalty_is_mean_squared_log_correction(self):
        with torch.no_grad():
            self.model.beta.copy_(torch.tensor([[0.1, -0.2, 0.3, 0.0], [0.05, 0.0, 0.0, -0.4]]))
            self.model.log_scale.copy_(torch.tensor([0.2, -0.1]))
        mean_square = self.model.log_corrections().square().mean(dim=(1, 2)).mean()

        torch.testing.assert_close(self.model.identity_penalty(), mean_square, atol=1e-5, rtol=0)

    def test_log_scale_alone_rescales_depth(self):
        with torch.no_grad():
            self.model.log_scale.copy_(torch.log(torch.tensor([2.0, 0.5])))
        refined = self.model.refine(self.base, self.valid)

        torch.testing.assert_close(refined[1], torch.full((10, 14), 1.0))

    def test_result_applies_the_trained_correction_at_any_resolution(self):
        with torch.no_grad():
            self.model.beta.normal_(generator=torch.Generator().manual_seed(2))
        result = FeatureDepthOptimizationResult(
            image_ids=(7, 9), log_corrections=self.model.log_corrections().detach(),
            beta=self.model.beta.detach(), log_scales=self.model.log_scale.detach(),
            retained_ranks=self.model.retained_ranks, optimization_size=(10, 14),
            iterations_completed=0, final_pair_count=0, processing_seconds=0.0,
        )
        refined, valid = result.refine_map(9, self.base[1], self.valid[1], torch.eye(3), device="cpu")

        torch.testing.assert_close(refined, self.model.refine(self.base, self.valid)[1].detach())
        self.assertTrue(valid.all())
        self.assertEqual(
            result.refine_map(9, torch.ones(20, 28), torch.ones(20, 28, dtype=torch.bool),
                              torch.eye(3), device="cpu")[0].shape,
            (20, 28),
        )
        self.assertEqual(resample_correction(result.log_corrections, (3, 4)).shape, (2, 3, 4))


if __name__ == "__main__":
    unittest.main()
