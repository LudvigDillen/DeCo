import unittest

import torch

from depth_refinement.optimization.features import whiten_features
from depth_refinement.optimization.lm import (
    feature_basis,
    levenberg_marquardt_feature_depth,
    pair_terms,
)
from depth_refinement.optimization.normals import camera_rays
from depth_refinement.optimization.optimizer import DepthOptimizerConfig

HEIGHT, WIDTH = 12, 16


def _scene(log_scales, seed=0):
    """Cameras looking at the curved surface z = 5 + 0.05 x^2, each depth map scaled by its log-scale.

    The surface is curved because for any plane, per-image scales can map every view onto
    one parallel plane, which leaves the scales free.
    """
    generator = torch.Generator().manual_seed(seed)
    count = len(log_scales)
    intrinsics = torch.tensor([[12.0, 0, 7.5], [0, 12.0, 5.5], [0, 0, 1]]).expand(count, 3, 3)
    camera_to_world = torch.eye(4).repeat(count, 1, 1)
    camera_to_world[:, 0, 3] = torch.linspace(-0.3, 0.3, count)
    camera_to_world[:, 1, 3] = 0.1 * torch.randn(count, generator=generator)
    camera_to_world[:, 2, 3] = torch.linspace(0.0, 0.8, count)
    world_to_camera = torch.linalg.inv(camera_to_world)
    # Ray (r_x, r_y, 1) from centre c hits the surface at the near root t of
    # a t^2 + b t + c = 0, with a = 0.05 r_x^2, b = 0.1 c_x r_x - 1, c = 5 + 0.05 c_x^2 - c_z.
    rays_x = camera_rays(intrinsics, HEIGHT, WIDTH)[..., 0]  # [N, H, W]
    centres = camera_to_world[:, :3, 3, None, None]
    a = 0.05 * rays_x.square()
    b = 0.1 * centres[:, 0] * rays_x - 1
    c = 5.0 + 0.05 * centres[:, 0].square() - centres[:, 2]
    surface_depths = 2 * c / (-b + torch.sqrt(b.square() - 4 * a * c))
    depths = surface_depths * torch.exp(torch.tensor(log_scales))[:, None, None]
    features = torch.randn((count, 5, 4, 5), generator=generator)
    whitened = [whiten_features(f, rank=3, eigenvalue_floor=0.0) for f in features]
    return depths.clone(), intrinsics.clone(), camera_to_world, world_to_camera, torch.stack(whitened)


class PairTermsJacobianTest(unittest.TestCase):
    def test_gradient_matches_autograd(self):
        depths, intrinsics, camera_to_world, world_to_camera, features = _scene([0.0, 0.05, -0.04])
        valid = torch.ones_like(depths, dtype=torch.bool)
        valid[1, 3, 4] = False
        basis = feature_basis(features, (HEIGHT, WIDTH))
        rays = camera_rays(intrinsics, HEIGHT, WIDTH)
        log_base = torch.log(depths)
        pairs = torch.tensor([[i, j] for i in range(3) for j in range(3) if i != j])
        theta = (0.05 * torch.randn(basis.shape[:2], generator=torch.Generator().manual_seed(1)))
        theta.requires_grad_(True)

        log_depths = log_base + torch.einsum("nr,nrhw->nhw", theta, basis)
        terms = pair_terms(log_depths, valid, basis, rays, intrinsics, camera_to_world,
                           world_to_camera, pairs, jacobian=False)
        (0.5 * terms.e[terms.candidates].square().sum()).backward()

        with torch.no_grad():
            terms = pair_terms(log_depths.detach(), valid, basis, rays, intrinsics,
                               camera_to_world, world_to_camera, pairs, jacobian=True)
            gradient = torch.zeros_like(theta)
            source, target = pairs.unbind(dim=1)
            gradient.index_add_(0, source, torch.einsum(
                "brl,bl->br", basis[source].flatten(2), terms.kappa * terms.e))
            gradient.index_add_(0, target, torch.einsum(
                "brl,bl->br", terms.phi_j_q, terms.e * terms.candidates))

        self.assertGreater(int(terms.candidates.sum()), 100)
        torch.testing.assert_close(gradient, theta.grad, atol=1e-5, rtol=1e-4)


class LevenbergMarquardtTest(unittest.TestCase):
    def test_recovers_per_image_scales_on_a_curved_surface(self):
        log_scales = [0.0, 0.1, -0.05]
        depths, intrinsics, camera_to_world, world_to_camera, features = _scene(log_scales)
        config = DepthOptimizerConfig(
            parameterization="vggt-features", optimizer="lm", normal_weight=0.0,
            identity_weight=0.0, graduated_nonconvexity=False, residual_threshold=0.5,
            minimum_valid_fraction=0.05, lm_iterations=15,
        )
        run = levenberg_marquardt_feature_depth(
            depths, torch.ones_like(depths, dtype=torch.bool), intrinsics, camera_to_world,
            world_to_camera, features, (3, 3, 3), pair_evaluation_size=(HEIGHT, WIDTH),
            config=config,
        )

        self.assertGreater(run.iterations_completed, 0)
        torch.testing.assert_close(run.theta[:, -1], -torch.tensor(log_scales), atol=5e-3, rtol=0)


if __name__ == "__main__":
    unittest.main()
