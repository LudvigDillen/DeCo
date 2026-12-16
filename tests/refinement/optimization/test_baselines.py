import unittest

import torch

from depth_refinement.optimization.baselines import PerImageDepthAffine


class PerImageDepthAffineTest(unittest.TestCase):
    def test_both_modes_start_at_identity_and_keep_invalid_pixels_zero(self):
        depths = torch.tensor([[[2.0, 4.0, float("nan")]], [[3.0, 5.0, 8.0]]])
        masks = torch.tensor([[[True, True, False]], [[True, False, True]]])
        expected = torch.tensor([[[2.0, 4.0, 0.0]], [[3.0, 0.0, 8.0]]])
        for mode in ("baseline-scale", "baseline-affine", "baseline-inverse-affine"):
            model = PerImageDepthAffine(2, mode, device=torch.device("cpu"))
            torch.testing.assert_close(model.refine(depths, masks), expected)
            torch.testing.assert_close(model.identity_penalty(depths, masks), torch.tensor(0.0))

    def test_scale_is_positive_and_image_specific(self):
        model = PerImageDepthAffine(2, "baseline-scale", device=torch.device("cpu"))
        with torch.no_grad():
            model.log_scales[:] = torch.tensor([0.0, torch.log(torch.tensor(2.0))])
        depths = torch.ones(2, 1, 2)
        refined = model.refine(depths, torch.ones_like(depths, dtype=torch.bool))
        torch.testing.assert_close(refined[:, 0, 0], torch.tensor([1.0, 2.0]))
        self.assertEqual(len(tuple(model.parameters())), 1)

    def test_affine_shift_uses_original_pixel_rays(self):
        model = PerImageDepthAffine(2, "baseline-affine", device=torch.device("cpu"))
        with torch.no_grad():
            model.log_scales[:] = torch.log(torch.tensor([2.0, 1.0]))
            model.shifts[:] = torch.tensor([1.0, -1.0])
        depths = torch.tensor([[[2.0, 4.0]], [[3.0, 5.0]]])
        refined = model.refine(depths, torch.ones_like(depths, dtype=torch.bool))
        torch.testing.assert_close(refined, torch.tensor([[[5.0, 9.0]], [[2.0, 4.0]]]))
        self.assertEqual(len(tuple(model.parameters())), 2)
        self.assertGreater(model.identity_penalty(depths, torch.ones_like(depths, dtype=torch.bool)), 0)

    def test_inverse_affine_depths_and_invalid_denominators(self):
        model = PerImageDepthAffine(2, "baseline-inverse-affine", device=torch.device("cpu"))
        with torch.no_grad():
            model.log_scales[:] = torch.log(torch.tensor([2.0, 1.0]))
            model.shifts[:] = torch.tensor([0.25, -1.0])
        depths = torch.tensor([[[2.0, 4.0, 6.0]], [[0.5, 1.0, 2.0]]])
        masks = torch.ones_like(depths, dtype=torch.bool)
        refined = model.refine(depths, masks)
        torch.testing.assert_close(
            refined,
            torch.tensor([[[0.8, 4.0 / 3.0, 12.0 / 7.0]], [[1.0, 0.0, 0.0]]]),
        )
        self.assertEqual(len(tuple(model.parameters())), 2)
        self.assertGreater(model.identity_penalty(depths, masks), 0)
        refined.sum().backward()
        self.assertTrue(torch.isfinite(model.log_scales.grad).all())
        self.assertTrue(torch.isfinite(model.shifts.grad).all())

    def test_invalid_depths_do_not_affect_penalty_or_gradients(self):
        model = PerImageDepthAffine(1, "baseline-affine", device=torch.device("cpu"))
        with torch.no_grad():
            model.shifts.fill_(0.5)
        masks = torch.tensor([[[True, False]]])
        clean = torch.tensor([[[2.0, 0.0]]])
        contaminated = torch.tensor([[[2.0, float("nan")]]])
        torch.testing.assert_close(
            model.identity_penalty(clean, masks),
            model.identity_penalty(contaminated, masks),
        )
        model.refine(contaminated, masks).sum().backward()
        self.assertTrue(torch.isfinite(model.log_scales.grad).all())
        self.assertTrue(torch.isfinite(model.shifts.grad).all())


if __name__ == "__main__":
    unittest.main()
