from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from depth_refinement.cli import parse_args
from depth_refinement.optimization.normals import (
    camera_rays,
    depth_normals,
    load_moge_reference_normals,
    normal_depth_continuity_mask,
    normal_preservation_loss,
)


class NormalPreservationTest(unittest.TestCase):
    def setUp(self):
        self.depths = torch.full((1, 5, 6), 3.0)
        self.masks = torch.ones_like(self.depths, dtype=torch.bool)
        self.intrinsics = torch.tensor(
            [[[10.0, 0.0, 2.5], [0.0, 10.0, 2.0], [0.0, 0.0, 1.0]]]
        )
        self.rays = camera_rays(self.intrinsics, 5, 6)
        self.reference_normals, self.reference_valid = depth_normals(
            self.depths, self.masks, self.rays
        )

    def test_normal_source_cli_defaults_to_depth(self):
        self.assertEqual(parse_args(["stump"]).depth_normal_source, "depth")
        self.assertEqual(
            parse_args(["stump", "--depth-normal-source", "moge"]).depth_normal_source,
            "moge",
        )
        self.assertEqual(parse_args(["stump"]).depth_normal_max_relative_jump, 0.0)
        self.assertEqual(parse_args([
            "stump", "--depth-normal-max-relative-jump", "0.05",
        ]).depth_normal_max_relative_jump, 0.05)

    def test_depth_continuity_mask_checks_each_neighbor_and_includes_threshold(self):
        depths = torch.full_like(self.depths, 20)
        self.assertTrue(normal_depth_continuity_mask(depths, self.masks).all())
        for row, column in ((1, 3), (3, 3), (2, 2), (2, 4)):
            changed = depths.clone()
            changed[0, row, column] = 21  # Exactly 5% from center 20.
            self.assertTrue(normal_depth_continuity_mask(changed, self.masks)[0, 1, 2])
            changed[0, row, column] = 22
            self.assertFalse(normal_depth_continuity_mask(changed, self.masks)[0, 1, 2])
            self.assertTrue(normal_depth_continuity_mask(changed, self.masks, 0).all())
            self.assertTrue(normal_depth_continuity_mask(changed, self.masks, 0.10)[0, 1, 2])

    def test_depth_continuity_mask_excludes_invalid_neighbors(self):
        for value in (0, -1, float("nan"), float("inf")):
            depths = self.depths.clone()
            depths[0, 2, 4] = value
            self.assertFalse(normal_depth_continuity_mask(depths, self.masks)[0, 1, 2])
        masks = self.masks.clone()
        masks[0, 2, 4] = False
        self.assertFalse(normal_depth_continuity_mask(self.depths, masks)[0, 1, 2])

    def test_optimization_uses_one_fixed_mask_for_both_normal_sources(self):
        from unittest.mock import patch
        from depth_refinement.optimization.optimizer import (
            DepthOptimizerConfig, optimize_depth_bank,
        )

        depths = self.depths.repeat(2, 1, 1)
        depths[:, 2, 3] = 4  # A depth discontinuity that must remain masked.
        depths[1] *= 1.04  # Multiview disagreement drives updates during the test.
        masks = self.masks.repeat(2, 1, 1)
        expected = normal_depth_continuity_mask(depths, masks)
        intrinsics = self.intrinsics.repeat(2, 1, 1)
        rays = self.rays.repeat(2, 1, 1, 1)
        reference, valid = depth_normals(depths, masks, rays)
        poses = torch.eye(4)[None].repeat(2, 1, 1)
        for source in ("depth", "moge"):
            with self.subTest(source=source), patch(
                "depth_refinement.optimization.optimizer.normal_depth_continuity_mask",
                wraps=normal_depth_continuity_mask,
            ) as mask_spy, patch(
                "depth_refinement.optimization.optimizer.normal_preservation_loss",
                wraps=normal_preservation_loss,
            ) as loss_spy:
                result = optimize_depth_bank(
                    depths, masks, intrinsics, poses, poses, image_ids=(1, 2),
                    pair_evaluation_size=(5, 6), normal_reference=(reference, valid),
                    config=DepthOptimizerConfig(iterations=3, normal_weight=0.01,
                                               normal_source=source, snapshot_interval=0),
                )
                self.assertEqual(result.iterations_completed, 3)
                self.assertEqual(mask_spy.call_count, 1)
                self.assertEqual(loss_spy.call_count, 3)
                self.assertFalse(mask_spy.call_args.args[0].requires_grad)
                for call in loss_spy.call_args_list:
                    torch.testing.assert_close(call.args[4], valid & expected)

    def test_cached_normals_resize_renormalize_and_match_winding(self):
        normals = np.zeros((10, 12, 3), dtype=np.float16)
        normals[..., 2] = -2  # Opposite sign and non-unit length.
        with TemporaryDirectory() as directory:
            path = Path(directory) / "normal.npz"
            np.savez_compressed(path, normal=normals)
            reference, valid = load_moge_reference_normals(
                path, torch.ones((1, 10, 12), dtype=torch.bool), self.rays
            )
        torch.testing.assert_close(reference, self.reference_normals)
        self.assertTrue(valid.all())
        self.assertFalse(reference.requires_grad)

    def test_cached_normals_exclude_masked_nonfinite_and_zero_vectors(self):
        normals = self.rays.numpy()[0].copy()
        normals[1, 1] = np.nan
        normals[1, 2] = 0
        masks = self.masks.clone()
        masks[0, 1, 3] = False
        with TemporaryDirectory() as directory:
            path = Path(directory) / "normal.npz"
            np.savez_compressed(path, normal=normals)
            reference, valid = load_moge_reference_normals(path, masks, self.rays)
            with self.assertRaisesRegex(FileNotFoundError, "--save_normals"):
                load_moge_reference_normals(path.with_name("missing.npz"), masks, self.rays)
            with self.assertRaisesRegex(ValueError, "resolution mismatch"):
                load_moge_reference_normals(path, masks[:, :-1], self.rays)
        self.assertFalse(valid[0, 0, :3].any())
        self.assertTrue(torch.isfinite(reference).all())
        torch.testing.assert_close(reference[~valid], torch.zeros_like(reference[~valid]))

    def test_moge_reference_drives_all_parameterizations(self):
        from unittest.mock import patch
        from depth_refinement.optimization.optimizer import (
            DepthOptimizerConfig, optimize_depth_bank, optimize_mlp_depth_bank,
            optimize_baseline_depth_bank,
        )

        depths = self.depths.repeat(2, 1, 1)
        masks = self.masks.repeat(2, 1, 1)
        intrinsics = self.intrinsics.repeat(2, 1, 1)
        poses = torch.eye(4)[None].repeat(2, 1, 1)
        reference = self.reference_normals.repeat(2, 1, 1, 1).requires_grad_()
        valid = self.reference_valid.repeat(2, 1, 1)
        for name, optimize in (
            ("dense-affine", optimize_depth_bank),
            ("point-mlp", optimize_mlp_depth_bank),
            ("baseline-affine", optimize_baseline_depth_bank),
        ):
            config = DepthOptimizerConfig(
                iterations=1, normal_weight=0.01, normal_source="moge",
                parameterization=name, snapshot_interval=0,
            )
            with self.subTest(name=name), patch(
                "depth_refinement.optimization.optimizer.depth_normals",
                side_effect=AssertionError("Must use cached reference"),
            ):
                result = optimize(
                    depths, masks, intrinsics, poses, poses, image_ids=(1, 2),
                    pair_evaluation_size=(5, 6), config=config,
                    normal_reference=(reference, valid),
                )
                self.assertEqual(result.iterations_completed, 1)
                self.assertIsNone(reference.grad)
                with self.assertRaisesRegex(ValueError, "requires cached"):
                    optimize(
                        depths, masks, intrinsics, poses, poses, image_ids=(1, 2),
                        pair_evaluation_size=(5, 6), config=config,
                    )

    def test_uniform_depth_scale_preserves_normals(self):
        loss = normal_preservation_loss(
            1.7 * self.depths,
            self.masks,
            self.rays,
            self.reference_normals,
            self.reference_valid,
        )

        torch.testing.assert_close(loss, torch.tensor(0.0), atol=1e-6, rtol=0)

    def test_local_depth_change_has_finite_gradient_and_positive_loss(self):
        refined = self.depths.clone()
        refined[0, 2, 3] = 4.0
        refined.requires_grad_()
        loss = normal_preservation_loss(
            refined,
            self.masks,
            self.rays,
            self.reference_normals,
            self.reference_valid,
        )
        loss.backward()

        self.assertGreater(loss.item(), 0)
        self.assertTrue(torch.isfinite(refined.grad).all())

    def test_invalid_neighborhoods_are_excluded(self):
        masks = self.masks.clone()
        masks[0, 2, 3] = False
        _, valid = depth_normals(self.depths, masks, self.rays)

        self.assertFalse(valid[0, 1, 2])
        self.assertFalse(valid[0, 0, 2])
        self.assertFalse(valid[0, 2, 2])


if __name__ == "__main__":
    unittest.main()
