import unittest
from dataclasses import replace
from unittest.mock import ANY, Mock, patch

import numpy as np
import torch

from depth_refinement.cli import parse_args
from depth_refinement.optimization.optimizer import (
    DepthOptimizationResult,
    DepthOptimizerConfig,
    _depth_residual_loss,
    _optimization_residual_threshold,
    optimize_baseline_depth_bank,
    optimize_depth_bank,
    optimize_mlp_depth_bank,
)
from depth_refinement.optimization.mlp import (
    PerImageDepthMLP,
    fixed_normalized_camera_points,
)
from depth_refinement.optimization.residuals import (
    calculate_directed_pairs,
    multiview_depth_residuals,
)


def _intrinsics(image_count, height, width):
    matrix = torch.tensor(
        [[10.0, 0.0, (width - 1) / 2], [0.0, 10.0, (height - 1) / 2], [0.0, 0.0, 1.0]]
    )
    return matrix[None].repeat(image_count, 1, 1)


class DepthOptimizerTest(unittest.TestCase):
    def test_excluded_pairs_never_enter_training(self):
        depths = torch.full((3, 3, 4), 5.0)
        masks = torch.ones_like(depths, dtype=torch.bool)
        poses = torch.eye(4)[None].repeat(3, 1, 1)
        result = optimize_mlp_depth_bank(
            depths, masks, _intrinsics(3, 3, 4), poses, poses,
            image_ids=(10, 20, 30), pair_evaluation_size=(3, 4),
            config=DepthOptimizerConfig(
                iterations=1, pair_batch_size=2, snapshot_interval=0,
                excluded_pairs=((0, 1), (1, 0)),
            ),
        )
        self.assertEqual(result.final_pair_count, 4)

    def test_mlp_reuses_one_depth_bank_across_pair_batches(self):
        depths = torch.stack((torch.full((3, 4), 5.0), torch.full((3, 4), 5.2)))
        masks = torch.ones_like(depths, dtype=torch.bool)
        intrinsics = _intrinsics(2, 3, 4)
        poses = torch.eye(4)[None].repeat(2, 1, 1)
        config = DepthOptimizerConfig(
            iterations=1, learning_rate=0.001, identity_weight=0.01,
            pair_batch_size=1, pairs_per_iteration=2, snapshot_interval=0,
            random_seed=3,
        )
        original_refine = PerImageDepthMLP.refine
        forward_calls = []

        def counted_refine(model, *args, **kwargs):
            forward_calls.append(1)
            return original_refine(model, *args, **kwargs)

        with patch.object(PerImageDepthMLP, "refine", counted_refine):
            result = optimize_mlp_depth_bank(
                depths, masks, intrinsics, poses, poses,
                image_ids=(10, 20), pair_evaluation_size=(3, 4), config=config,
            )
        self.assertEqual(result.final_pair_count, 2)
        self.assertEqual(len(forward_calls), 1)

        # Reference: recompute the MLP for each pair, as the old loop did.
        model = PerImageDepthMLP(2, device=torch.device("cpu"), random_seed=3)
        normalized, _, _ = fixed_normalized_camera_points(depths, masks, intrinsics)
        optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
        pairs = torch.tensor([[0, 1], [1, 0]])
        generator = torch.Generator().manual_seed(config.random_seed)
        for index in torch.randperm(2, generator=generator):
            residuals = multiview_depth_residuals(
                model.refine(depths, normalized, masks), masks, intrinsics,
                poses, poses, pairs[index : index + 1],
            ).residuals
            (residuals.square().mean() / 2).backward()
        correction = model.log_correction(normalized)
        (config.identity_weight * correction[masks].square().mean()).backward()
        optimizer.step()
        for actual, expected in zip(result.model.parameters(), model.parameters()):
            torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)

        original_log_correction = PerImageDepthMLP.log_correction
        correction_calls = []

        def counted_log_correction(model, *args, **kwargs):
            correction_calls.append(1)
            return original_log_correction(model, *args, **kwargs)

        with patch.object(PerImageDepthMLP, "log_correction", counted_log_correction):
            optimize_mlp_depth_bank(
                depths, masks, intrinsics, poses, poses,
                image_ids=(10, 20), pair_evaluation_size=(3, 4),
                config=replace(config, identity_weight=0),
            )
        self.assertEqual(len(correction_calls), 1)

    def test_scalar_baselines_reduce_two_view_disagreement(self):
        depths = torch.stack((torch.full((3, 4), 5.0), torch.full((3, 4), 5.2)))
        masks = torch.ones_like(depths, dtype=torch.bool)
        intrinsics = _intrinsics(2, 3, 4)
        poses = torch.eye(4)[None].repeat(2, 1, 1)
        pairs = torch.tensor([[0, 1], [1, 0]])
        initial = multiview_depth_residuals(
            depths, masks, intrinsics, poses, poses, pairs
        ).residuals.abs().mean()

        for mode in ("baseline-scale", "baseline-affine", "baseline-inverse-affine"):
            with self.subTest(mode=mode):
                result = optimize_baseline_depth_bank(
                    depths, masks, intrinsics, poses, poses,
                    image_ids=(10, 20), pair_evaluation_size=(3, 4),
                    config=DepthOptimizerConfig(
                        parameterization=mode, iterations=30,
                        learning_rate=0.01, identity_weight=0.01,
                        pair_batch_size=2, pairs_per_iteration=2,
                        log_interval=100,
                    ),
                )
                if mode == "baseline-inverse-affine":
                    refined = depths / (
                        result.scales[:, None, None]
                        + result.shifts[:, None, None] * depths
                    )
                else:
                    refined = depths * result.scales[:, None, None]
                    refined += result.shifts[:, None, None]
                final = multiview_depth_residuals(
                    refined, masks, intrinsics, poses, poses, pairs
                ).residuals.abs().mean()
                self.assertLess(final, initial)
                self.assertEqual(result.parameterization, mode)
                self.assertEqual(result.final_pair_count, 2)
                self.assertEqual(result.paired_image_ids, (10, 20))
                self.assertTrue((result.scales > 0).all())
                if mode == "baseline-scale":
                    torch.testing.assert_close(result.shifts, torch.zeros(2))

                full_depth, full_valid = result.refine_map(
                    10, torch.full((5, 6), 5.0),
                    torch.ones((5, 6), dtype=torch.bool), torch.eye(3),
                    device="cpu",
                )
                expected_depth = (
                    5.0 / (result.scales[0] + 5.0 * result.shifts[0])
                    if mode == "baseline-inverse-affine"
                    else 5.0 * result.scales[0] + result.shifts[0]
                )
                torch.testing.assert_close(
                    full_depth, torch.full((5, 6), expected_depth)
                )
                self.assertTrue(full_valid.all())

                if mode == "baseline-inverse-affine":
                    invalid_result = replace(
                        result, scales=torch.ones(2), shifts=torch.tensor([-1.0, 0.0])
                    )
                    trial = torch.tensor([[0.5, 1.0, 2.0, float("nan")]])
                    corrected, valid = invalid_result.refine_map(
                        10, trial, torch.ones_like(trial, dtype=torch.bool),
                        torch.eye(3), device="cpu",
                    )
                    torch.testing.assert_close(
                        corrected, torch.tensor([[1.0, 0.0, 0.0, 0.0]])
                    )
                    torch.testing.assert_close(
                        valid, torch.tensor([[True, False, False, False]])
                    )

    def test_graduated_residual_threshold_reaches_end_by_halfway(self):
        config = DepthOptimizerConfig(
            iterations=5, residual_threshold=0.17, graduated_nonconvexity=True
        )
        thresholds = [
            _optimization_residual_threshold(config, iteration)
            for iteration in range(config.iterations)
        ]
        np.testing.assert_allclose(thresholds, [0.20, 0.15, 0.10, 0.10, 0.10])
        custom = DepthOptimizerConfig(
            iterations=3, graduated_nonconvexity=True,
            graduated_threshold_start=0.30, graduated_threshold_end=0.12,
        )
        np.testing.assert_allclose(
            [_optimization_residual_threshold(custom, i) for i in range(3)],
            [0.30, 0.12, 0.12],
        )
        self.assertEqual(
            _optimization_residual_threshold(
                DepthOptimizerConfig(iterations=5, residual_threshold=0.17), 4
            ),
            0.17,
        )

    def test_schedule_applies_to_pair_selection_and_loss(self):
        depths = torch.stack((torch.full((3, 4), 5.0), torch.full((3, 4), 5.2)))
        masks = torch.ones_like(depths, dtype=torch.bool)
        poses = torch.eye(4)[None].repeat(2, 1, 1)
        with patch(
            "depth_refinement.optimization.optimizer.calculate_directed_pairs",
            wraps=calculate_directed_pairs,
        ) as select_pairs, patch(
            "depth_refinement.optimization.optimizer.multiview_depth_residuals",
            wraps=multiview_depth_residuals,
        ) as calculate_residuals:
            optimize_depth_bank(
                depths, masks, _intrinsics(2, 3, 4), poses, poses,
                image_ids=(1, 2), pair_evaluation_size=(3, 4),
                config=DepthOptimizerConfig(
                    iterations=3, learning_rate=1e-5, identity_weight=0.01,
                    graduated_nonconvexity=True, pair_update_interval=1,
                    graduated_threshold_start=0.30, graduated_threshold_end=0.12,
                    pair_batch_size=2, pairs_per_iteration=2,
                ),
            )

        np.testing.assert_allclose(
            [call.kwargs["residual_threshold"] for call in select_pairs.call_args_list],
            [0.30, 0.12, 0.12],
        )
        np.testing.assert_allclose(
            [call.kwargs["residual_threshold"] for call in calculate_residuals.call_args_list],
            [0.30, 0.12, 0.12],
        )

    def test_huber_matches_mse_near_zero_and_is_robust_to_large_residuals(self):
        residuals = torch.tensor([0.01, 0.10])
        losses = _depth_residual_loss(
            residuals, DepthOptimizerConfig(loss="huber", huber_delta=0.05)
        )

        self.assertAlmostEqual(losses[0].item(), 0.01**2)
        self.assertLess(losses[1], residuals[1].square())

    def test_l1_depth_loss_uses_absolute_residuals(self):
        residuals = torch.tensor([-0.10, 0.0, 0.20], requires_grad=True)
        losses = _depth_residual_loss(residuals, DepthOptimizerConfig(loss="l1"))
        torch.testing.assert_close(losses, torch.tensor([0.10, 0.0, 0.20]))
        losses.sum().backward()
        torch.testing.assert_close(residuals.grad, torch.tensor([-1.0, 0.0, 1.0]))

    def test_l1_depth_loss_is_selectable_from_cli(self):
        self.assertEqual(parse_args(["stump", "--depth-loss", "l1"]).depth_loss, "l1")

    def test_reduces_two_view_depth_disagreement(self):
        height, width = 3, 4
        depths = torch.stack(
            (torch.full((height, width), 5.0), torch.full((height, width), 5.2))
        )
        masks = torch.ones_like(depths, dtype=torch.bool)
        intrinsics = _intrinsics(2, height, width)
        poses = torch.eye(4)[None].repeat(2, 1, 1)
        pairs = torch.tensor([[0, 1], [1, 0]])
        initial = (
            multiview_depth_residuals(depths, masks, intrinsics, poses, poses, pairs)
            .residuals.abs()
            .mean()
        )

        scheduler = Mock()
        scheduler_patch = patch(
            "depth_refinement.optimization.optimizer.torch.optim.lr_scheduler.StepLR",
            return_value=scheduler,
        )
        scheduler_factory = scheduler_patch.start()
        self.addCleanup(scheduler_patch.stop)
        result = optimize_depth_bank(
            depths,
            masks,
            intrinsics,
            poses,
            poses,
            image_ids=(10, 20),
            pair_evaluation_size=(height, width),
            config=DepthOptimizerConfig(
                iterations=30,
                learning_rate=0.02,
                identity_weight=0.01,
                pair_update_interval=10,
                pair_batch_size=2,
                pairs_per_iteration=2,
                log_interval=100,
                snapshot_interval=10,
            ),
        )
        scheduler_factory.assert_called_once_with(ANY, step_size=100, gamma=0.8)
        self.assertEqual(scheduler.step.call_count, 30)
        refined = depths * result.alpha + result.beta
        final = (
            multiview_depth_residuals(refined, masks, intrinsics, poses, poses, pairs)
            .residuals.abs()
            .mean()
        )

        self.assertEqual(result.iterations_completed, 30)
        self.assertEqual(result.final_pair_count, 2)
        self.assertEqual(
            [snapshot.iteration for snapshot in result.history.snapshots],
            [0, 10, 20, 30],
        )
        self.assertLess(final, initial)

    def test_returns_identity_when_no_pair_passes(self):
        depths = torch.stack((torch.full((3, 4), 5.0), torch.full((3, 4), 10.0)))
        masks = torch.ones_like(depths, dtype=torch.bool)
        poses = torch.eye(4)[None].repeat(2, 1, 1)

        result = optimize_depth_bank(
            depths,
            masks,
            _intrinsics(2, 3, 4),
            poses,
            poses,
            image_ids=(1, 2),
            pair_evaluation_size=(3, 4),
            config=DepthOptimizerConfig(iterations=2),
        )

        self.assertEqual(result.iterations_completed, 0)
        self.assertEqual(result.paired_image_ids, ())
        torch.testing.assert_close(result.alpha, torch.ones_like(depths))
        torch.testing.assert_close(result.beta, torch.zeros_like(depths))

    def test_applies_upsampled_affine_maps(self):
        result = DepthOptimizationResult(
            image_ids=(7,),
            alpha=torch.full((1, 2, 2), 2.0),
            beta=torch.full((1, 2, 2), 1.0),
            optimization_size=(2, 2),
            iterations_completed=1,
            final_pair_count=1,
            processing_seconds=0.1,
        )
        depth, valid = result.apply(
            7,
            np.full((4, 6), 3.0, dtype=np.float32),
            np.ones((4, 6), dtype=bool),
        )

        np.testing.assert_allclose(depth, 7.0)
        self.assertTrue(valid.all())

        torch_depth, torch_valid = result.refine_map(
            7,
            torch.full((4, 6), 3.0),
            torch.ones((4, 6), dtype=torch.bool),
            torch.eye(3),
            device="cpu",
        )
        torch.testing.assert_close(torch_depth, torch.full((4, 6), 7.0))
        self.assertTrue(torch_valid.all())

    def test_mlp_reduces_two_view_depth_disagreement(self):
        for parameterization in ("point-mlp", "baseline-z-mlp"):
            with self.subTest(parameterization=parameterization):
                self._check_mlp_depth_refinement(parameterization)

    def _check_mlp_depth_refinement(self, parameterization):
        height, width = 3, 4
        depths = torch.stack(
            (torch.full((height, width), 5.0), torch.full((height, width), 5.2))
        )
        masks = torch.ones_like(depths, dtype=torch.bool)
        intrinsics = _intrinsics(2, height, width)
        poses = torch.eye(4)[None].repeat(2, 1, 1)
        pairs = torch.tensor([[0, 1], [1, 0]])
        initial = multiview_depth_residuals(
            depths, masks, intrinsics, poses, poses, pairs
        ).residuals.abs().mean()

        result = optimize_mlp_depth_bank(
            depths,
            masks,
            intrinsics,
            poses,
            poses,
            image_ids=(10, 20),
            pair_evaluation_size=(height, width),
            config=DepthOptimizerConfig(
                iterations=40,
                learning_rate=0.001,
                identity_weight=0.01,
                normal_weight=0.01,
                pair_update_interval=10,
                pair_batch_size=1,
                pairs_per_iteration=2,
                log_interval=100,
                random_seed=3,
                parameterization=parameterization,
            ),
        )
        normalized_points, _, _ = fixed_normalized_camera_points(
            depths, masks, intrinsics
        )
        with torch.inference_mode():
            refined = result.model.refine(depths, normalized_points, masks)
        final = multiview_depth_residuals(
            refined, masks, intrinsics, poses, poses, pairs
        ).residuals.abs().mean()

        self.assertEqual(result.iterations_completed, 40)
        self.assertEqual(result.final_pair_count, 2)
        self.assertEqual(
            [snapshot.iteration for snapshot in result.history.snapshots], [0, 40]
        )
        self.assertEqual(result.coordinate_centers.shape, (2, 3))
        self.assertEqual(result.coordinate_scales.shape, (2,))
        self.assertEqual(result.coordinate_centers.device, depths.device)
        self.assertEqual(next(result.model.parameters()).device, depths.device)
        self.assertEqual(
            result.model.input_dim, 1 if parameterization == "baseline-z-mlp" else 3
        )
        self.assertLess(final, initial)

        full_depth, full_valid = result.refine_map(
            10, depths[0], masks[0], intrinsics[0], device="cpu"
        )
        rows = torch.tensor([0, 2])
        columns = torch.tensor([1, 3])
        pixels = torch.stack((columns, rows), dim=-1)
        sampled_depth, sampled_valid = result.refine_samples(
            10,
            depths[0, rows, columns],
            masks[0, rows, columns],
            pixels,
            intrinsics[0],
            device="cpu",
        )
        torch.testing.assert_close(sampled_depth, full_depth[rows, columns])
        torch.testing.assert_close(sampled_valid, full_valid[rows, columns])


if __name__ == "__main__":
    unittest.main()
