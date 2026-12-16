import unittest
from unittest.mock import patch

import torch

from depth_refinement.optimization.normals import camera_rays
from depth_refinement.optimization.residuals import (
    calculate_directed_pairs,
    downsample_depth_bank,
    multiview_depth_residuals,
    sampled_camera_depth_residuals,
    should_update_directed_pairs,
)


def _intrinsics(image_count, height, width, focal=10.0):
    intrinsics = torch.tensor(
        [[focal, 0.0, (width - 1) / 2], [0.0, focal, (height - 1) / 2], [0.0, 0.0, 1.0]]
    )
    return intrinsics[None].repeat(image_count, 1, 1)


def _poses(image_count):
    return torch.eye(4)[None].repeat(image_count, 1, 1)


class DownsampleDepthBankTest(unittest.TestCase):
    def test_downsamples_bank_and_rescales_intrinsics(self):
        bank = downsample_depth_bank(
            torch.full((2, 6, 8), 5.0),
            _intrinsics(2, 6, 8, focal=20.0),
            output_size=(3, 4),
        )

        self.assertEqual(bank.depths.shape, (2, 3, 4))
        self.assertEqual(bank.valid_masks.shape, (2, 3, 4))
        self.assertEqual(bank.intrinsics.shape, (2, 3, 3))
        self.assertTrue(bank.valid_masks.all())
        torch.testing.assert_close(bank.depths, torch.full((2, 3, 4), 5.0))
        self.assertEqual(bank.intrinsics[0, 0, 0], 10.0)
        self.assertEqual(bank.intrinsics[0, 1, 1], 10.0)
        self.assertEqual(bank.intrinsics[0, 0, 2], 1.5)
        self.assertEqual(bank.intrinsics[0, 1, 2], 1.0)

    def test_invalid_support_stays_invalid(self):
        depths = torch.full((1, 4, 4), 5.0)
        mask = torch.ones((1, 4, 4), dtype=torch.bool)
        mask[0, :2, :2] = False

        bank = downsample_depth_bank(
            depths,
            _intrinsics(1, 4, 4),
            valid_masks=mask,
            output_size=(2, 2),
        )

        self.assertFalse(bank.valid_masks[0, 0, 0])
        self.assertEqual(bank.depths[0, 0, 0], 0.0)


class MultiViewDepthResidualTest(unittest.TestCase):
    def test_sparse_samples_match_dense_residuals_and_gradients(self):
        depths = torch.full((2, 3, 4), 5.0, requires_grad=True)
        with torch.no_grad():
            depths[1] += 0.2
        masks = torch.ones_like(depths, dtype=torch.bool)
        intrinsics = _intrinsics(2, 3, 4)
        poses = _poses(2)
        dense = multiview_depth_residuals(
            depths, masks, intrinsics, poses, poses, torch.tensor([[0, 1]])
        )
        points = (camera_rays(intrinsics[:1], 3, 4) * depths[:1, ..., None])
        with patch(
            "depth_refinement.optimization.residuals.F.grid_sample", wraps=torch.nn.functional.grid_sample
        ) as sample:
            sparse, valid = sampled_camera_depth_residuals(
                points.flatten(1, 2), masks[:1].flatten(1),
                depths[1:], masks[1:], intrinsics[1:],
            )
            self.assertEqual(sample.call_count, 1)
        torch.testing.assert_close(sparse[valid], dense.residuals)
        dense_grad = torch.autograd.grad(dense.residuals.sum(), depths, retain_graph=True)[0]
        sparse_grad = torch.autograd.grad(sparse[valid].sum(), depths)[0]
        torch.testing.assert_close(sparse_grad, dense_grad)

    def test_cached_rays_match_per_pair_solve_and_gradients(self):
        depths = torch.full((3, 4, 5), 5.0)
        depths[1] += 0.1
        intrinsics = _intrinsics(3, 4, 5)
        intrinsics[1, 0, 0] = 12.0
        intrinsics[2, 1, 1] = 8.0
        pairs = torch.tensor([[0, 1], [2, 1], [1, 0]])
        rays = camera_rays(intrinsics, 4, 5)

        rows, columns = torch.meshgrid(torch.arange(4), torch.arange(5), indexing="ij")
        pixels = torch.stack((columns, rows, torch.ones_like(columns)), dim=-1)
        pixels = pixels.reshape(1, 20, 3).to(depths.dtype)
        old_rays = torch.linalg.solve(
            intrinsics.index_select(0, pairs[:, 0]),
            pixels.expand(len(pairs), -1, -1).transpose(1, 2),
        ).transpose(1, 2)
        torch.testing.assert_close(rays.reshape(3, 20, 3)[pairs[:, 0]], old_rays)

        poses = _poses(3)
        plain_depths = depths.clone().requires_grad_()
        cached_depths = depths.clone().requires_grad_()
        plain = multiview_depth_residuals(
            plain_depths, torch.ones_like(depths, dtype=torch.bool),
            intrinsics, poses, poses, pairs,
        )
        cached = multiview_depth_residuals(
            cached_depths, torch.ones_like(depths, dtype=torch.bool),
            intrinsics, poses, poses, pairs, rays=rays,
        )
        torch.testing.assert_close(cached.residuals, plain.residuals)
        torch.testing.assert_close(cached.valid_counts, plain.valid_counts)
        plain.residuals.square().mean().backward()
        cached.residuals.square().mean().backward()
        torch.testing.assert_close(cached_depths.grad, plain_depths.grad)

    def test_masked_nonfinite_depth_has_finite_gradients(self):
        depths = torch.full((2, 3, 4), 5.0, requires_grad=True)
        masks = torch.ones_like(depths, dtype=torch.bool)
        intrinsics = _intrinsics(2, 3, 4)
        poses = _poses(2)
        with torch.no_grad():
            depths[0, 0, 0] = torch.nan
        masks[0, 0, 0] = False

        result = multiview_depth_residuals(
            depths,
            masks,
            intrinsics,
            poses,
            poses,
            torch.tensor([[0, 1], [1, 0]]),
        )
        result.residuals.square().mean().backward()

        self.assertTrue(torch.isfinite(result.residuals).all())
        self.assertTrue(torch.isfinite(depths.grad).all())

    def test_uses_nhw_bank_and_symmetric_residual_threshold(self):
        depths = torch.stack(
            (torch.full((3, 4), 9.5), torch.full((3, 4), 10.0))
        ).requires_grad_()
        poses = _poses(2)

        result = multiview_depth_residuals(
            depths,
            torch.ones_like(depths, dtype=torch.bool),
            _intrinsics(2, 3, 4),
            poses,
            poses,
            torch.tensor([[0, 1]]),
            residual_threshold=0.1,
        )

        self.assertEqual(len(result), 12)
        torch.testing.assert_close(result.valid_counts, torch.tensor([12]))
        torch.testing.assert_close(
            result.residuals,
            torch.full((12,), 0.5 / 9.75),
        )
        result.residuals.mean().backward()
        self.assertIsNotNone(depths.grad)
        self.assertTrue((depths.grad[0] != 0).any())
        self.assertTrue((depths.grad[1] != 0).any())

        rejected = multiview_depth_residuals(
            depths.detach(),
            torch.ones_like(depths, dtype=torch.bool),
            _intrinsics(2, 3, 4),
            poses,
            poses,
            torch.tensor([[0, 1]]),
            residual_threshold=0.04,
        )
        self.assertEqual(len(rejected), 0)

    def test_multiple_directed_pairs(self):
        depths = torch.full((3, 3, 4), 5.0)
        poses = _poses(3)
        result = multiview_depth_residuals(
            depths,
            torch.ones_like(depths, dtype=torch.bool),
            _intrinsics(3, 3, 4),
            poses,
            poses,
            torch.tensor([[0, 1], [2, 1]]),
        )

        self.assertEqual(len(result), 24)
        torch.testing.assert_close(result.valid_counts, torch.tensor([12, 12]))
        torch.testing.assert_close(
            result.pair_indices[:12], torch.zeros(12, dtype=torch.long)
        )
        torch.testing.assert_close(
            result.pair_indices[12:], torch.ones(12, dtype=torch.long)
        )

    def test_rejects_points_behind_target_camera(self):
        depths = torch.full((2, 3, 4), 5.0)
        camera_to_world = _poses(2)
        world_to_camera = _poses(2)
        world_to_camera[1, 2, 3] = -6.0

        result = multiview_depth_residuals(
            depths,
            torch.ones_like(depths, dtype=torch.bool),
            _intrinsics(2, 3, 4),
            camera_to_world,
            world_to_camera,
            torch.tensor([[0, 1]]),
        )

        self.assertEqual(len(result), 0)
        torch.testing.assert_close(result.valid_counts, torch.tensor([0]))

    def test_current_depth_bank_can_contain_affine_updates(self):
        base_depths = torch.full((2, 3, 4), 5.0)
        alpha = torch.ones_like(base_depths, requires_grad=True)
        beta = torch.zeros_like(base_depths, requires_grad=True)
        alpha.data[0].fill_(1.01)
        current_depths = base_depths * alpha + beta
        poses = _poses(2)

        result = multiview_depth_residuals(
            current_depths,
            torch.ones_like(base_depths, dtype=torch.bool),
            _intrinsics(2, 3, 4),
            poses,
            poses,
            torch.tensor([[0, 1]]),
        )
        result.residuals.square().mean().backward()

        self.assertIsNotNone(alpha.grad)
        self.assertIsNotNone(beta.grad)
        self.assertTrue((alpha.grad != 0).any())
        self.assertTrue((beta.grad != 0).any())

    def test_empty_pair_batch(self):
        depths = torch.ones((2, 3, 4), requires_grad=True)
        poses = _poses(2)
        result = multiview_depth_residuals(
            depths,
            torch.ones_like(depths, dtype=torch.bool),
            _intrinsics(2, 3, 4),
            poses,
            poses,
            torch.empty((0, 2), dtype=torch.long),
        )

        self.assertEqual(len(result), 0)
        self.assertEqual(result.valid_counts.shape, (0,))

    def test_rejects_invalid_options(self):
        depths = torch.ones((2, 3, 4))
        poses = _poses(2)
        with self.assertRaisesRegex(ValueError, "residual_threshold"):
            multiview_depth_residuals(
                depths,
                torch.ones_like(depths, dtype=torch.bool),
                _intrinsics(2, 3, 4),
                poses,
                poses,
                torch.tensor([[0, 1]]),
                residual_threshold=0.0,
            )
        with self.assertRaisesRegex(ValueError, "must not upsample"):
            downsample_depth_bank(
                depths,
                _intrinsics(2, 3, 4),
                output_size=(4, 4),
            )


class DirectedPairSelectionTest(unittest.TestCase):
    def test_builds_one_ray_bank_for_all_candidate_batches(self):
        depths = torch.full((3, 3, 4), 5.0)
        intrinsics = _intrinsics(3, 3, 4)
        poses = _poses(3)
        with patch(
            "depth_refinement.optimization.residuals.camera_rays", wraps=camera_rays
        ) as build_rays:
            plain = calculate_directed_pairs(
                depths, torch.ones_like(depths, dtype=torch.bool), intrinsics,
                poses, poses, pair_batch_size=1,
            )
        self.assertEqual(build_rays.call_count, 1)
        cached = calculate_directed_pairs(
            depths, torch.ones_like(depths, dtype=torch.bool), intrinsics,
            poses, poses, pair_batch_size=1,
            rays=camera_rays(intrinsics, 3, 4),
        )
        torch.testing.assert_close(cached.directed_pairs, plain.directed_pairs)
        torch.testing.assert_close(cached.valid_counts, plain.valid_counts)

    def test_checks_all_non_self_directions(self):
        depths = torch.stack(
            (
                torch.full((3, 4), 5.0),
                torch.full((3, 4), 5.0),
                torch.full((3, 4), 10.0),
            )
        )
        poses = _poses(3)

        result = calculate_directed_pairs(
            depths,
            torch.ones_like(depths, dtype=torch.bool),
            _intrinsics(3, 3, 4),
            poses,
            poses,
            pair_batch_size=2,
        )

        self.assertEqual(result.candidate_count, 6)
        torch.testing.assert_close(
            result.directed_pairs,
            torch.tensor([[0, 1], [1, 0]]),
        )
        torch.testing.assert_close(result.valid_counts, torch.tensor([12, 12]))
        torch.testing.assert_close(result.valid_fractions, torch.ones(2))

    def test_requires_minimum_fraction_and_supports_lower_resolution(self):
        depths = torch.full((2, 6, 8), 5.0)
        masks = torch.ones_like(depths, dtype=torch.bool)
        masks[0, :, :4] = False
        poses = _poses(2)

        accepted = calculate_directed_pairs(
            depths,
            masks,
            _intrinsics(2, 6, 8, focal=20.0),
            poses,
            poses,
            minimum_valid_fraction=0.5,
            evaluation_size=(3, 4),
            pair_batch_size=1,
        )

        self.assertEqual(accepted.evaluation_size, (3, 4))
        self.assertEqual(accepted.minimum_valid_count, 6)
        torch.testing.assert_close(
            accepted.directed_pairs,
            torch.tensor([[0, 1], [1, 0]]),
        )
        torch.testing.assert_close(accepted.valid_counts, torch.tensor([6, 6]))

        rejected = calculate_directed_pairs(
            depths,
            masks,
            _intrinsics(2, 6, 8, focal=20.0),
            poses,
            poses,
            minimum_valid_fraction=0.51,
            evaluation_size=(3, 4),
        )
        self.assertEqual(len(rejected), 0)
        self.assertEqual(rejected.minimum_valid_count, 7)

    def test_pair_update_schedule(self):
        self.assertTrue(should_update_directed_pairs(0))
        self.assertFalse(should_update_directed_pairs(99))
        self.assertTrue(should_update_directed_pairs(100))
        self.assertTrue(should_update_directed_pairs(14, update_interval=7))
        with self.assertRaisesRegex(ValueError, "update_interval"):
            should_update_directed_pairs(0, update_interval=0)


if __name__ == "__main__":
    unittest.main()
