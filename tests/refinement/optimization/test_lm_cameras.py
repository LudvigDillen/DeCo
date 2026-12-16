import math
import unittest

import torch

from depth_refinement.optimization.lm_cameras import (
    LOCAL_SIZE,
    CameraLmConfig,
    edge_pair_terms,
    forward_difference_maps,
    levenberg_marquardt_edges,
    sample_pixel_centred,
    se3_exp,
    skew,
    strongest_pairs,
)

_DEFAULT_DTYPE = torch.get_default_dtype()


def setUpModule():
    torch.set_default_dtype(torch.float64)  # exact Jacobian comparisons


def tearDownModule():
    torch.set_default_dtype(_DEFAULT_DTYPE)


def _twist(xi):
    M = torch.zeros(4, 4)
    M[:3, :3] = skew(xi[3:])
    M[:3, 3] = xi[:3]
    return M


def _look_at(center, target=torch.zeros(3)):
    """World-to-camera pose of a camera at ``center`` looking at ``target`` (y down)."""
    forward = (target - center) / torch.linalg.norm(target - center)
    right = torch.linalg.cross(torch.tensor([0.0, -1.0, 0.0]), forward)
    right = right / torch.linalg.norm(right)
    down = torch.linalg.cross(forward, right)
    R = torch.stack((right, down, forward))
    T = torch.eye(4)
    T[:3, :3] = R
    T[:3, 3] = -R @ center
    return T


def _intrinsics(f, aspect=1.0, cx=39.5, cy=29.5):
    return torch.tensor([[f, 0, cx], [0, f * aspect, cy], [0, 0, 1.0]])


class Se3ExpTest(unittest.TestCase):
    def test_matches_the_matrix_exponential(self):
        generator = torch.Generator().manual_seed(0)
        for scale in (0.0, 1e-6, 0.1, 2.0):
            xi = torch.randn(6, generator=generator) * scale
            torch.testing.assert_close(se3_exp(xi), torch.linalg.matrix_exp(_twist(xi)),
                                       rtol=1e-10, atol=1e-12)

    def test_first_order_action(self):
        xi = torch.tensor([1e-4, -2e-4, 3e-4, 2e-4, -1e-4, 5e-5])
        x = torch.tensor([0.3, -0.2, 2.0])
        moved = (se3_exp(xi) @ torch.cat((x, torch.ones(1))))[:3]
        torch.testing.assert_close(moved, x + torch.linalg.cross(xi[3:], x) + xi[:3], atol=1e-7, rtol=0)


class InterpolantGradientTest(unittest.TestCase):
    def test_forward_differences_give_the_exact_bilinear_derivative(self):
        generator = torch.Generator().manual_seed(1)
        field = torch.rand(1, 7, 9, generator=generator)
        q = (torch.rand(1, 20, 2, generator=generator) * torch.tensor([7.6, 5.6]) + 0.2).requires_grad_()
        value = sample_pixel_centred(field[:, None], q)[0, 0]
        grad, = torch.autograd.grad(value.sum(), q)
        maps = forward_difference_maps(field)
        qd = q.detach()
        gx = sample_pixel_centred(maps[:, :1], torch.stack((qd[..., 0].floor(), qd[..., 1]), -1))[0, 0]
        gy = sample_pixel_centred(maps[:, 1:], torch.stack((qd[..., 0], qd[..., 1].floor()), -1))[0, 0]
        torch.testing.assert_close(torch.stack((gx, gy), -1), grad[0])


def _scene(seed=0, images=3, edges=40, height=60, width=80):
    """Random cameras around the origin, edge pixels with depths, smooth random distance maps."""
    generator = torch.Generator().manual_seed(seed)
    centers = [torch.tensor([3.0 * math.sin(a), 0.3 * k, -3.0 * math.cos(a)])
               for k, a in enumerate(torch.linspace(-0.35, 0.35, images).tolist())]
    T = torch.stack([_look_at(c) for c in centers])
    K = torch.stack((_intrinsics(70.0), _intrinsics(64.0, aspect=1.02)))
    camera_index = torch.tensor([0, 1, 0][:images])
    pixels = torch.rand(images, edges, 2, generator=generator) * torch.tensor([50.0, 34.0]) + torch.tensor([15.0, 13.0])
    depths = 2.6 + 0.5 * torch.rand(images, edges, generator=generator)
    y, x = torch.meshgrid(torch.arange(height), torch.arange(width), indexing="ij")
    fields = torch.stack([
        3 + torch.sin(0.21 * x + 0.5 * k) * torch.cos(0.17 * y - 0.3 * k) + 0.02 * x
        for k in range(images)
    ]).double()
    hw = torch.tensor([[height, width]] * images)
    return T, K, camera_index, pixels, depths, fields, hw


class EdgeJacobianTest(unittest.TestCase):
    def test_analytic_jacobian_matches_autograd(self):
        T, K, camera_index, pixels, depths, fields, hw = _scene()
        N, C = len(T), len(K)
        size = 6 * N + C
        pairs = torch.tensor([[0, 1], [1, 0], [0, 2], [2, 1]])
        s, t = pairs.unbind(1)
        maps = torch.cat((fields[:, None], forward_difference_maps(fields)), 1)
        pixels_h = torch.cat((pixels, torch.ones_like(pixels[..., :1])), -1)
        valid = torch.ones_like(depths, dtype=torch.bool)

        def residuals(delta):
            T_new = se3_exp(delta[: 6 * N].view(N, 6)) @ T
            scale = torch.exp(delta[6 * N :])
            K_new = K.clone()
            K_new[:, 0, 0] = K[:, 0, 0] * scale
            K_new[:, 1, 1] = K[:, 1, 1] * scale
            x = (pixels_h @ torch.linalg.inv(K_new)[camera_index].transpose(1, 2)) * depths[..., None]
            return edge_pair_terms(x[s], valid[s], T_new[s], T_new[t], K_new[camera_index][t],
                                   hw[t], maps[t], jacobian=False).e

        x = (pixels_h @ torch.linalg.inv(K)[camera_index].transpose(1, 2)) * depths[..., None]
        terms = edge_pair_terms(x[s], valid[s], T[s], T[t], K[camera_index][t], hw[t], maps[t],
                                jacobian=True)
        self.assertGreater(int(terms.valid.sum()), 100)
        numeric = torch.func.jacrev(residuals)(torch.zeros(size))  # [B, P, size]
        offsets = torch.arange(6)
        index = torch.cat((6 * s[:, None] + offsets, 6 * t[:, None] + offsets,
                           (6 * N + camera_index[s])[:, None], (6 * N + camera_index[t])[:, None]), 1)
        analytic = torch.zeros_like(numeric)
        for k in range(LOCAL_SIZE):  # index_add: a shared camera's two gamma columns add
            analytic.scatter_add_(2, index[:, None, k:k + 1].expand(-1, numeric.shape[1], 1),
                                  terms.jacobian[..., k:k + 1])
        mask = terms.valid[..., None].expand_as(numeric)
        torch.testing.assert_close(analytic[mask], numeric[mask], rtol=1e-6, atol=1e-8)


class DepthJacobianTest(unittest.TestCase):
    def test_log_depth_derivative_matches_autograd(self):
        T, K, camera_index, pixels, depths, fields, hw = _scene()
        pairs = torch.tensor([[0, 1], [1, 0], [2, 1]])
        s, t = pairs.unbind(1)
        maps = torch.cat((fields[:, None], forward_difference_maps(fields)), 1)
        pixels_h = torch.cat((pixels, torch.ones_like(pixels[..., :1])), -1)
        x = (pixels_h @ torch.linalg.inv(K)[camera_index].transpose(1, 2)) * depths[..., None]
        valid = torch.ones_like(depths, dtype=torch.bool)

        def residuals(log_depth):  # [B, P] log-depth change of every source edge
            return edge_pair_terms(x[s] * torch.exp(log_depth)[..., None], valid[s], T[s], T[t],
                                   K[camera_index][t], hw[t], maps[t], jacobian=False).e

        terms = edge_pair_terms(x[s], valid[s], T[s], T[t], K[camera_index][t], hw[t], maps[t],
                                jacobian=True)
        self.assertGreater(int(terms.valid.sum()), 50)
        numeric = torch.func.jacrev(residuals)(torch.zeros(len(pairs), x.shape[1]))
        diagonal = numeric.diagonal(dim1=0, dim2=2).diagonal(dim1=0, dim2=1)  # [B, P]
        torch.testing.assert_close(terms.log_depth[terms.valid], diagonal[terms.valid],
                                   rtol=1e-6, atol=1e-8)


def _edge_scene(seed=0, height=120, width=160):
    """Edges of random 3D segments seen by four cameras, with exact distance transforms.

    Edges are rounded to pixels, so the ground truth is only optimal up to that
    quantisation; 160x120 keeps it well below the tolerances checked here.
    """
    generator = torch.Generator().manual_seed(seed)
    starts = torch.rand(25, 3, generator=generator) * 1.6 - 0.8
    ends = starts + torch.randn(25, 3, generator=generator) * 0.5
    samples = torch.linspace(0, 1, 120)
    world = (starts[:, None] * (1 - samples[:, None]) + ends[:, None] * samples[:, None]).reshape(-1, 3)
    centers = [torch.tensor([3.2 * math.sin(a), 0.4 * math.cos(3 * a), -3.2 * math.cos(a)])
               for a in (-0.4, -0.12, 0.15, 0.42)]
    T = torch.stack([_look_at(c) for c in centers])
    K = _intrinsics(0.75 * width, cx=(width - 1) / 2, cy=(height - 1) / 2)[None]
    camera_index = torch.zeros(4, dtype=torch.long)
    grid = torch.stack(torch.meshgrid(torch.arange(width), torch.arange(height), indexing="xy"), -1)
    grid = grid.reshape(-1, 2).double()
    pixels, depths, fields = [], [], []
    for pose in T:
        camera = world @ pose[:3, :3].T + pose[:3, 3]
        projected = camera @ K[0].T
        uv = projected[:, :2] / projected[:, 2:]
        inside = (uv[:, 0] >= 0) & (uv[:, 0] <= width - 1) & (uv[:, 1] >= 0) & (uv[:, 1] <= height - 1)
        rounded = uv[inside].round().long()
        key, inverse = torch.unique(rounded[:, 1] * width + rounded[:, 0], return_inverse=True)
        nearest = torch.full((len(key),), math.inf).scatter_reduce(
            0, inverse, camera[inside][:, 2], reduce="amin")  # visible depth per edge pixel
        edge = torch.stack((key % width, key // width), -1).double()
        pixels.append(edge)
        depths.append(nearest)
        fields.append(torch.cdist(grid, edge).min(1).values.reshape(height, width))
    count = max(len(p) for p in pixels)
    padded = torch.zeros(4, count, 2)
    depth = torch.zeros(4, count)
    valid = torch.zeros(4, count, dtype=torch.bool)
    for i, (p, d) in enumerate(zip(pixels, depths)):
        padded[i, : len(p)], depth[i, : len(p)], valid[i, : len(p)] = p, d, True
    hw = torch.tensor([[height, width]] * 4)
    return T, K, camera_index, padded, depth, valid, torch.stack(fields), hw


class EdgeLmTest(unittest.TestCase):
    def test_recovers_perturbed_poses_and_focal_length(self):
        T, K, camera_index, pixels, depths, valid, fields, hw = _edge_scene()
        generator = torch.Generator().manual_seed(3)
        noise = torch.randn(4, 6, generator=generator) * torch.tensor([0.03] * 3 + [0.01] * 3)
        noise[0] = 0  # the reference camera is the gauge
        T_start = se3_exp(noise) @ T
        K_start = K.clone()
        K_start[:, :2, :2] *= 1.03
        pairs = torch.tensor([[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]])
        run = levenberg_marquardt_edges(
            pixels, depths, valid, camera_index, K_start, T_start, fields, hw, pairs,
            CameraLmConfig(iterations=40))
        self._check_recovery(run, T, K, camera_index, pixels, depths, valid, fields, hw, pairs,
                             T_start)

    def _check_recovery(self, run, T, K, camera_index, pixels, depths, valid, fields, hw, pairs,
                        T_start):
        at_truth = levenberg_marquardt_edges(  # one evaluation at the ground truth, final clamp
            pixels, depths, valid, camera_index, K, T, fields, hw, pairs,
            CameraLmConfig(iterations=1, clamp_start=6.0, clamp_end=6.0, max_step_attempts=1))

        def rotation_error_deg(A, B):
            R = A[:, :3, :3] @ B[:, :3, :3].transpose(1, 2)
            cos = ((R.diagonal(dim1=1, dim2=2).sum(-1) - 1) / 2).clamp(-1, 1)
            return torch.rad2deg(torch.arccos(cos)).max()

        self.assertLess(run.costs[-1], 1.01 * at_truth.costs[0])  # reaches the optimum
        self.assertLess(float(rotation_error_deg(T_start, T)), 0.7)
        self.assertLess(float(rotation_error_deg(run.world_to_camera, T)), 0.15)
        self.assertLess(abs(float(run.intrinsics[0, 0, 0] / K[0, 0, 0]) - 1), 0.003)
        torch.testing.assert_close(run.world_to_camera[0], T_start[0])  # gauge held fixed

    def test_recovers_poses_and_depths_with_a_depth_basis(self):
        T, K, camera_index, pixels, depths, valid, fields, hw = _edge_scene()
        height, width = hw[0].tolist()
        # Basis per image: a tilt in x and y and the log scale (last column, ones).
        basis = torch.stack((pixels[..., 0] / width - 0.5, pixels[..., 1] / height - 0.5,
                             torch.ones_like(depths)), -1)
        generator = torch.Generator().manual_seed(4)
        theta_true = torch.randn(4, 3, generator=generator) * torch.tensor([0.05, 0.05, 0.04])
        theta_true[0, 2] = 0  # the reference image's scale is the gauge
        base = depths * torch.exp(-(basis * theta_true[:, None]).sum(-1))  # theta_true is exact
        noise = torch.randn(4, 6, generator=generator) * torch.tensor([0.02] * 3 + [0.007] * 3)
        noise[0] = 0
        T_start = se3_exp(noise) @ T
        pairs = torch.tensor([[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]])
        at_truth = levenberg_marquardt_edges(
            pixels, depths, valid, camera_index, K, T, fields, hw, pairs,
            CameraLmConfig(iterations=1, clamp_start=6.0, clamp_end=6.0, max_step_attempts=1))
        start_depth_error = float(((base / depths - 1).abs())[valid].median())
        self.assertGreater(start_depth_error, 0.02)
        # All edges, and a third of them as residual sources (the depths cover all edges).
        for edge_samples in (0, depths.shape[1] // 3):
            with self.subTest(edge_samples=edge_samples):
                run = levenberg_marquardt_edges(
                    pixels, base, valid, camera_index, K, T_start, fields, hw, pairs,
                    CameraLmConfig(iterations=100, edge_samples=edge_samples), depth_basis=basis)
                self.assertEqual(run.depths.shape, depths.shape)
                depth_error = float(((run.depths / depths - 1).abs())[valid].median())
                self.assertLess(run.costs[-1], 1.01 * at_truth.costs[0])
                self.assertLess(depth_error, 0.2 * start_depth_error)
                torch.testing.assert_close(run.world_to_camera[0], T_start[0])  # gauge: pose ...
                self.assertEqual(float(run.depth_coefficients[0, 2]), 0.0)  # ... and scale
                # Depth is freed once the cameras converge at the final clamp, before the latest switch.
                self.assertLess(CameraLmConfig().clamp_iterations, run.depth_free_iteration)
                self.assertLess(run.depth_free_iteration, 50)


class StrongestPairsTest(unittest.TestCase):
    def test_every_image_keeps_its_strongest_pairs(self):
        pairs = torch.tensor([[0, 1], [0, 2], [0, 3], [1, 2], [2, 3]])
        scores = torch.tensor([5.0, 9.0, 1.0, 7.0, 3.0])
        # Image 0 keeps (0,2); 1 keeps (1,2); 2 keeps (0,2); 3 keeps (2,3).
        self.assertEqual(strongest_pairs(pairs, scores, 1).tolist(),
                         [False, True, False, True, True])
        # Image 0 keeps (0,2), (0,1); 3 keeps (2,3), (0,3): every pair survives.
        self.assertTrue(strongest_pairs(pairs, scores, 2).all())

    def test_zero_keeps_all(self):
        pairs = torch.tensor([[0, 1], [1, 2]])
        self.assertTrue(strongest_pairs(pairs, torch.tensor([1.0, 2.0]), 0).all())


if __name__ == "__main__":
    unittest.main()
