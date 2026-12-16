import unittest
from unittest.mock import patch

import torch

from depth_refinement.optimization.mlp import (
    PerImageDepthMLP,
    fixed_normalized_camera_points,
)


class PerImageDepthMLPTest(unittest.TestCase):
    def test_cpu_forward_and_parameters_remain_float32(self):
        model = PerImageDepthMLP(1, device=torch.device("cpu"))
        points = torch.randn(1, 6, 3)
        observed_dtypes = []
        original_bmm = torch.bmm

        def record_bmm(*args):
            result = original_bmm(*args)
            observed_dtypes.append(result.dtype)
            return result

        with patch("depth_refinement.optimization.mlp.torch.bmm", side_effect=record_bmm):
            correction = model.log_correction(points)
        self.assertEqual(correction.dtype, torch.float32)
        self.assertEqual(set(observed_dtypes), {torch.float32})
        self.assertTrue(all(p.dtype == torch.float32 for p in model.parameters()))

    @unittest.skipUnless(
        torch.cuda.is_available() and torch.cuda.is_bf16_supported(including_emulation=False),
        "Native CUDA BF16 is unavailable",
    )
    def test_cuda_mlp_matmuls_use_bfloat16_with_float32_updates(self):
        model = PerImageDepthMLP(1, device=torch.device("cuda"))
        points = torch.randn(1, 6, 3, device="cuda")
        observed_dtypes = []
        original_bmm = torch.bmm

        def record_bmm(*args):
            result = original_bmm(*args)
            observed_dtypes.append(result.dtype)
            return result

        optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
        with patch("depth_refinement.optimization.mlp.torch.bmm", side_effect=record_bmm):
            correction = model.log_correction(points)
        ((correction - 0.1) ** 2).mean().backward()
        optimizer.step()
        self.assertEqual(correction.dtype, torch.float32)
        self.assertIn(torch.bfloat16, observed_dtypes)
        self.assertTrue(all(p.dtype == torch.float32 for p in model.parameters()))
        self.assertTrue(all(torch.isfinite(p).all() for p in model.parameters()))

    def test_identity_initialization_is_deterministic_and_image_specific(self):
        first = PerImageDepthMLP(
            2, device=torch.device("cpu"), random_seed=7
        )
        second = PerImageDepthMLP(
            2, device=torch.device("cpu"), random_seed=7
        )
        points = torch.randn(2, 3, 4, 3)
        depths = torch.ones(2, 3, 4)
        masks = torch.ones_like(depths, dtype=torch.bool)

        torch.testing.assert_close(first.refine(depths, points, masks), depths)
        for first_parameter, second_parameter in zip(
            first.parameters(), second.parameters()
        ):
            torch.testing.assert_close(first_parameter, second_parameter)

        with torch.no_grad():
            first.biases[-1][0] = 100
            first.biases[-1][1] = -100
        refined = first.refine(depths, points, masks)
        torch.testing.assert_close(refined[0], torch.full((3, 4), 2.0))
        torch.testing.assert_close(refined[1], torch.full((3, 4), 0.5))

    def test_positional_encoding_layer_norm_and_gradients(self):
        model = PerImageDepthMLP(
            2, device=torch.device("cpu"), random_seed=3
        )
        points = torch.randn(2, 3, 4, 3)
        encoded = model.apply_positional_encoding(points)

        self.assertEqual(encoded.shape, (2, 3, 4, 33))
        self.assertIn("frequencies", dict(model.named_buffers()))
        log_correction = model.log_correction(points)
        self.assertTrue(torch.isfinite(log_correction).all())
        log_correction.sum().backward()
        self.assertTrue(torch.isfinite(model.weights[-1].grad).all())
        self.assertGreater(model.weights[-1].grad.abs().sum(), 0)

    def test_z_only_mlp_ignores_xy_and_has_z_gradients(self):
        model = PerImageDepthMLP(2, device=torch.device("cpu"), z_only=True)
        points = torch.randn(2, 3, 4, 3, requires_grad=True)
        encoded = model.apply_positional_encoding(points)
        self.assertEqual(encoded.shape, (2, 3, 4, 11))
        torch.testing.assert_close(model.log_correction(points), torch.zeros(2, 3, 4))

        # Nonzero output weights ensure that independence from XY is not just
        # a consequence of the identity initialization.
        with torch.no_grad():
            model.weights[-1].fill_(0.1)
        changed_xy = points.detach().clone()
        changed_xy[..., :2] += 100
        correction = model.log_correction(points)
        torch.testing.assert_close(correction, model.log_correction(changed_xy))
        correction.sum().backward()
        torch.testing.assert_close(points.grad[..., :2], torch.zeros_like(points[..., :2]))
        self.assertGreater(points.grad[..., 2].abs().sum(), 0)

    def test_fixed_points_ignore_invalid_depths(self):
        clean_depths = torch.full((1, 3, 4), 5.0, requires_grad=True)
        contaminated_depths = clean_depths.detach().clone()
        contaminated_depths[0, 0, 0] = 1e9
        masks = torch.ones_like(clean_depths, dtype=torch.bool)
        masks[0, 0, 0] = False
        intrinsics = torch.tensor(
            [[[10.0, 0.0, 1.5], [0.0, 10.0, 1.0], [0.0, 0.0, 1.0]]]
        )

        clean = fixed_normalized_camera_points(clean_depths, masks, intrinsics)
        contaminated = fixed_normalized_camera_points(
            contaminated_depths, masks, intrinsics
        )

        for clean_value, contaminated_value in zip(clean, contaminated):
            torch.testing.assert_close(clean_value, contaminated_value)
            self.assertFalse(clean_value.requires_grad)
        torch.testing.assert_close(clean[0][0, 0, 0], torch.zeros(3))

        invalid_masks = masks.repeat(2, 1, 1)
        invalid_masks[1] = False
        with self.assertRaisesRegex(ValueError, r"\[1\]"):
            fixed_normalized_camera_points(
                clean_depths.detach().repeat(2, 1, 1),
                invalid_masks,
                intrinsics.repeat(2, 1, 1),
            )


if __name__ == "__main__":
    unittest.main()
