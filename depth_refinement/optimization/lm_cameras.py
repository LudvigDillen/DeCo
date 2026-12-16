"""Levenberg-Marquardt over camera poses, focal lengths and depths with EPO's edge residual.

The unknowns are a left perturbation ``xi_i = (chi_i, omega_i)`` of every world-to-camera
pose (``T_i <- Exp(xi_i) T_i``), the log focal length ``gamma_c`` of every camera
(``f_c = exp(gamma_c)``, the aspect ``f_y / f_x`` and the principal point stay fixed) and,
optionally, depth coefficients ``theta_i`` per image (step 2 of the joint LM): the edge
depth is ``d = d_0 exp(b(p)^T theta_i)`` with a fixed basis row ``b(p)`` per edge pixel,
e.g. the whitened VGGT-Omega features sampled at ``p`` and a 1 for the per-image log
scale. Without a basis the depths are fixed (step 1).

An edge pixel ``p`` of image ``i`` with depth ``d`` is lifted to ``x = d K_i^-1 [p; 1]``,
moved into camera ``j`` (``y = R_ij x + t_ij``), projected (``q = K_j y / y_3``), and its
residual is the distance transform of image ``j`` at ``q``, bilinear with pixel centres
at integer coordinates (EPO's convention). The objective is EPO's: per directed pair,
the mean over its valid edges of ``h_delta(min(e, tau))`` (clamp, then Huber), summed
over the two directions of a pair and averaged over pairs. Gauss-Newton uses the IRLS
weight of that robustifier, and the gradient of the distance transform is the exact
derivative of its bilinear interpolant (forward differences, not central ones, which
vanish on the edge pixels themselves).
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass, field
from typing import NamedTuple

import torch
import torch.nn.functional as F

from depth_refinement.optimization.schedules import graduated_residual_threshold

_LOGGER = logging.getLogger(__name__)

# Per directed pair, one residual touches xi_src (6), xi_tgt (6), gamma_src, gamma_tgt
# (and, with a depth basis, theta_src).
LOCAL_SIZE = 14


def skew(v: torch.Tensor) -> torch.Tensor:
    """``[v]_x`` for ``v`` of shape ``[..., 3]``, so that ``skew(a) @ b = a x b``."""
    zero = torch.zeros_like(v[..., 0])
    return torch.stack((
        torch.stack((zero, -v[..., 2], v[..., 1]), -1),
        torch.stack((v[..., 2], zero, -v[..., 0]), -1),
        torch.stack((-v[..., 1], v[..., 0], zero), -1),
    ), -2)


def se3_exp(xi: torch.Tensor) -> torch.Tensor:
    """Exact ``Exp`` of ``xi = (chi, omega)`` ``[..., 6]`` as ``[..., 4, 4]`` (Sola et al., (172)-(174)).

    ``R = I + A [w]_x + B [w]_x^2`` and ``V = I + B [w]_x + C [w]_x^2`` with
    ``A = sin t / t``, ``B = (1 - cos t) / t^2``, ``C = (t - sin t) / t^3`` and
    ``t = |w|``; Taylor series near ``t = 0`` keep values and gradients finite.
    """
    chi, omega = xi[..., :3], xi[..., 3:]

    # Taylor Expanisions for small angles (Sola et al., (175)-(177)).
    theta2 = (omega * omega).sum(-1)
    small = theta2 < 1e-8
    theta = torch.sqrt(torch.where(small, torch.ones_like(theta2), theta2))
    A = torch.where(small, 1 - theta2 / 6, torch.sin(theta) / theta)
    B = torch.where(small, 0.5 - theta2 / 24, (1 - torch.cos(theta)) / theta**2)
    C = torch.where(small, 1 / 6 - theta2 / 120, (theta - torch.sin(theta)) / theta**3)

    W = skew(omega)
    W2 = W @ W
    eye = torch.eye(3, dtype=xi.dtype, device=xi.device).expand_as(W)
    R = eye + A[..., None, None] * W + B[..., None, None] * W2
    V = eye + B[..., None, None] * W + C[..., None, None] * W2
    T = torch.zeros((*xi.shape[:-1], 4, 4), dtype=xi.dtype, device=xi.device)
    T[..., :3, :3] = R
    T[..., :3, 3] = (V @ chi[..., None])[..., 0]
    T[..., 3, 3] = 1
    return T


def forward_difference_maps(fields: torch.Tensor) -> torch.Tensor:
    """``[N, 2, H, W]`` forward differences of ``[N, H, W]`` maps in x and y (0 past the last pixel).

    Sampled bilinearly at ``(floor(q_x), q_y)`` and ``(q_x, floor(q_y))`` they give the
    exact derivative of the bilinear interpolant at ``q``.
    """
    dx = F.pad(fields[..., 1:] - fields[..., :-1], (0, 1))
    dy = F.pad(fields[..., 1:, :] - fields[..., :-1, :], (0, 0, 0, 1))
    return torch.stack((dx, dy), dim=1)


def sample_pixel_centred(maps: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """Bilinear sample of ``[B, C, H, W]`` at ``[B, P, 2]`` ``(x, y)`` with pixel centres at integers.

    Matches EPO's ``sample_distance_field`` (``align_corners=True``, border padding).
    """
    height, width = maps.shape[-2:]
    scale = q.new_tensor((2 / max(width - 1, 1), 2 / max(height - 1, 1)))
    grid = q * scale - 1
    return F.grid_sample(maps, grid[:, :, None], mode="bilinear", padding_mode="border",
                         align_corners=True)[..., 0]  # [B, C, P]


class EdgeTerms(NamedTuple):
    e: torch.Tensor  # [B, P] distance (px) at the projection, clamped into the image; 0 if not projected
    valid: torch.Tensor  # [B, P] projected and inside the target image
    jacobian: torch.Tensor | None  # [B, P, 14]: xi_src, xi_tgt, gamma_src, gamma_tgt
    projected: torch.Tensor | None = None  # [B, P] valid source, z > 0, finite projection
    # [B, P] de / dlog d of the source depth (a^T x = kappa = psi^T v)
    log_depth: torch.Tensor | None = None


def edge_pair_terms(
    points_source: torch.Tensor,  # [B, P, 3] edge points in the source camera, d K^-1 [p; 1]
    source_valid: torch.Tensor,  # [B, P]
    source_world_to_camera: torch.Tensor,  # [B, 4, 4]
    target_world_to_camera: torch.Tensor,  # [B, 4, 4]
    target_intrinsics: torch.Tensor,  # [B, 3, 3]
    target_hw: torch.Tensor,  # [B, 2] (H, W) of the target image
    target_maps: torch.Tensor,  # [B, 3, H, W]: distance transform, its x and y forward differences
    *,
    jacobian: bool,
) -> EdgeTerms:
    """Edge residuals of a batch of directed pairs and, optionally, their Jacobian rows."""
    eps = torch.finfo(points_source.dtype).eps
    R_s, t_s = source_world_to_camera[:, :3, :3], source_world_to_camera[:, :3, 3]
    R_t, t_t = target_world_to_camera[:, :3, :3], target_world_to_camera[:, :3, 3]
    R_ij = R_t @ R_s.transpose(1, 2)  # [B, 3, 3]
    t_ij = t_t - (R_ij @ t_s[..., None])[..., 0]  # [B, 3]
    y = points_source @ R_ij.transpose(1, 2) + t_ij[:, None]  # [B, P, 3]
    z = y[..., 2]
    safe_z = torch.where(z > eps, z, torch.ones_like(z))
    K = target_intrinsics
    q = (y @ K[:, :2].transpose(1, 2)) / safe_z[..., None]  # [B, P, 2]
    height = target_hw[:, 0, None].to(q.dtype)
    width = target_hw[:, 1, None].to(q.dtype)
    projected = source_valid & (z > eps) & torch.isfinite(q).all(-1)
    inside = (q[..., 0] >= 0) & (q[..., 0] < width) & (q[..., 1] >= 0) & (q[..., 1] < height)
    valid = projected & inside
    q = torch.where(projected[..., None], q, torch.zeros_like(q))
    # Border padding: outside the image this is the distance at the nearest border pixel, so
    # it is continuous as a projection leaves the image.
    e = sample_pixel_centred(target_maps[:, :1], q)[:, 0]
    e = torch.where(projected, e, torch.zeros_like(e))
    if not jacobian:
        return EdgeTerms(e, valid, None, projected)

    # Exact gradient of the bilinear interpolant (see forward_difference_maps).
    grad_x = sample_pixel_centred(target_maps[:, 1:2], torch.stack((q[..., 0].floor(), q[..., 1]), -1))
    grad_y = sample_pixel_centred(target_maps[:, 2:3], torch.stack((q[..., 0], q[..., 1].floor()), -1))
    grad = torch.stack((grad_x[:, 0], grad_y[:, 0]), -1)  # [B, P, 2]
    # J_pi = dq/dy = (K[:2] - q e_z^T) / y_z = f_j/y_z [1 0 -y_x/y_z; 0 a_j -a_j*y_y/y_z]
    # psi^T = grad^T J_pi, with grad = nabla DTF_j(q) (row form, as in the paper).

    J_pi = K[:, None, :2, :].expand(*q.shape[:2], 2, 3).clone()
    J_pi[..., 2] -= q
    J_pi = J_pi / safe_z[..., None, None]  # [B, P, 2, 3]
    psi = torch.einsum("bpk,bpkl->bpl", grad, J_pi)  # [B, P, 3], psi^T = de/dy

    # de/dxi_src = -psi^T R_ij [I, -[x]_x] = [-a^T, (a \cross x)^T] with a^T = psi^T R_ij
    a = torch.einsum("bpk,bkl->bpl", psi, R_ij)
    J_source = torch.cat((-a, torch.cross(a, points_source, dim=-1)), -1)
    # dy/dxi_tgt = [I, -[y]_x], so de/dxi_tgt = [psi^T, (y \cross psi)^T].
    J_target = torch.cat((psi, torch.cross(y, psi, dim=-1)), -1)
    # dy/dgamma_src = -d R_ij (r - e_z) = -R_ij (x - d e_z), so de/dgamma_src = -a^T (x - d e_z)
    #   = -(a_x x_x + a_y x_y); dq/dgamma_tgt = q - o, so de/dgamma_tgt = grad^T (q - o).
    J_gamma_source = -(a[..., 0] * points_source[..., 0] + a[..., 1] * points_source[..., 1])
    J_gamma_target = (grad * (q - K[:, None, :2, 2])).sum(-1)
    J = torch.cat((J_source, J_target, J_gamma_source[..., None], J_gamma_target[..., None]), -1)
    J = torch.where(valid[..., None], J, torch.zeros_like(J))
    # x = d r, so dx/dlog d = x and de/dlog d = a^T x. (same as kappa = psi^Tv)
    J_log_depth = torch.where(valid, (a * points_source).sum(-1), torch.zeros_like(e))
    return EdgeTerms(e, valid, J, projected, J_log_depth)


def clamped_huber(e: torch.Tensor, tau: float, delta: float) -> torch.Tensor:
    """EPO's per-sample robustifier ``h_delta(min(e, tau))`` for non-negative ``e``."""
    r = e.clamp(max=tau)
    return torch.where(r <= delta, 0.5 * r * r, delta * (r - 0.5 * delta))


def irls_weight(e: torch.Tensor, tau: float, delta: float) -> torch.Tensor:
    """Gauss-Newton weight of ``clamped_huber``: 1, then ``delta / e``, 0 at or above the clamp."""
    safe = e.clamp(min=delta)
    return torch.where(e >= tau, torch.zeros_like(e), torch.where(e <= delta, torch.ones_like(e), delta / safe))


def strongest_pairs(pairs: torch.Tensor, scores: torch.Tensor, per_image: int) -> torch.Tensor:
    """Mask of the pairs kept when every image keeps its ``per_image`` highest-scoring pairs.

    A pair is kept if it is among the strongest of either of its images, so every image keeps
    min(per_image, its degree) pairs and the cost of an LM iteration grows linearly with the
    number of images instead of with the view-graph density. Ties go to the earlier pair.

    Args:
        pairs: [U, 2] undirected image pairs.
        scores: [U] overlap of each pair (e.g. EPO's reprojection inliers).
        per_image: pairs kept per image; 0 keeps all.
    """
    U = len(pairs)
    if per_image <= 0 or U == 0:
        return torch.ones(U, dtype=torch.bool, device=pairs.device)
    ends = pairs.reshape(-1).long()  # image of each pair end, [2U]
    pair_of_end = torch.arange(U, device=pairs.device).repeat_interleave(2)
    order = torch.argsort(scores.repeat_interleave(2), descending=True, stable=True)
    order = order[torch.argsort(ends[order], stable=True)]  # by image, then by score
    images = ends[order]
    counts = torch.bincount(images)
    rank = torch.arange(2 * U, device=pairs.device) - (counts.cumsum(0) - counts)[images]
    keep = torch.zeros(U, dtype=torch.bool, device=pairs.device)
    keep[pair_of_end[order][rank < per_image]] = True
    return keep


@dataclass(frozen=True)
class CameraLmConfig:
    iterations: int = 50  # at most; the run stops earlier once converged
    clamp_start: float = 10.0  # px, annealed linearly over the first clamp_iterations
    clamp_end: float = 6.0
    # Iterations until the clamp reaches clamp_end (EPO's first half of 50 iterations),
    # independent of the iteration budget.
    clamp_iterations: int = 25
    huber_delta: float = 1.0  # px
    initial_damping: float = 1e-3  # relative to diag(H) (Marquardt)
    # Floor of the damping: after many good steps it would otherwise shrink to ~1e-20, and
    # max_step_attempts doublings could no longer raise it far enough when a step fails.
    min_damping: float = 1e-6
    max_step_attempts: int = 10
    # Stop once the clamp is final and an accepted step is below this: rotation (rad), log focal,
    # and translation relative to the median edge depth; 1e-5 is ~0.005 px at f = 500 px.
    step_tolerance: float = 1e-5
    # Directed pairs per chunk with all edges (~1.5x faster than 32, no gain above); with
    # edge_samples a chunk holds proportionally more pairs, so the same number of samples.
    pair_batch_size: int = 128
    max_jacobian_entries: int = 2**27  # caps a chunk's Jacobian (P x local size per pair), ~1 GiB
    optimize_focal: bool = True
    reference_image: int = 0  # its pose is held fixed (gauge)
    # Residuals in float64: in float32 the cost of a small step changes less than its rounding
    # error, so the gain ratio turns into noise and the damping cannot recover.
    float64: bool = True
    # With a depth basis: theta is held fixed (cameras only, like EPO's pose-only warm-up)
    # until the cameras converge at the final clamp (the stopping test below), and at the
    # latest for this fraction of the iterations; then cameras and depth are refined jointly.
    # Freeing depth from the start sent some scenes into a worse minimum.
    depth_start: float = 0.5
    # Residual sources: a fixed random subset (seed edge_seed) of at most this many edges per
    # image, 0 for all. The distance fields keep every edge, and the returned depths cover all
    # edges. EPO's 12288 edges per image give ~28000 residuals per unknown on large scenes.
    edge_samples: int = 0
    edge_seed: int = 0


@dataclass
class CameraLmRun:
    world_to_camera: torch.Tensor  # [N, 4, 4]
    intrinsics: torch.Tensor  # [C, 3, 3]
    iterations_completed: int
    costs: list[float] = field(default_factory=list)  # starting cost, then the cost after each iteration
    processing_seconds: float = 0.0
    depth_coefficients: torch.Tensor | None = None  # [N, n_theta] theta, with a depth basis
    depths: torch.Tensor | None = None  # [N, P] final edge depths (0 where invalid)
    depth_free_iteration: int | None = None  # first iteration with theta free (None: never)


def levenberg_marquardt_edges(
    pixels: torch.Tensor,  # [N, P, 2] edge pixels (x, y), integer pixel centres
    depths: torch.Tensor,  # [N, P] base depth d_0 at each edge pixel (the depth, without a basis)
    source_valid: torch.Tensor,  # [N, P] real (not padded) edges with finite positive depth
    camera_index: torch.Tensor,  # [N] long, camera of each image
    intrinsics: torch.Tensor,  # [C, 3, 3] initial intrinsics per camera
    world_to_camera: torch.Tensor,  # [N, 4, 4] initial poses
    distance_fields: torch.Tensor,  # [N, H, W] edge distance transform per image (px)
    image_hw: torch.Tensor,  # [N, 2] (H, W) of each image
    pairs: torch.Tensor,  # [U, 2] undirected image pairs (both directions are used)
    config: CameraLmConfig = CameraLmConfig(),
    *,
    depth_basis: torch.Tensor | None = None,  # [N, P, n_theta] b(p); last column the log scale (ones)
    depth_coefficients: torch.Tensor | None = None,  # [N, n_theta] initial theta (default 0)
    depth_active: torch.Tensor | None = None,  # [N, n_theta] coefficients to optimize (default all)
) -> CameraLmRun:
    """Refine poses, focal lengths and optionally depths with LM on EPO's edge objective.

    With ``depth_basis`` the edge depths are ``d_0 exp(b(p)^T theta_i)``. Its last column
    must be the per-image log scale: the reference image's log-scale is held fixed together with
    its pose, which removes the similarity gauge (7 DoF) that free depths add. The fixed pose,
    fixes SE(3) and the fix mean depth fixes the scale.
    """
    start = time.perf_counter()
    device = pixels.device
    dtype = torch.float64 if config.float64 else pixels.dtype
    output_dtype = depths.dtype
    pixels, depths, distance_fields = pixels.to(dtype), depths.to(dtype), distance_fields.to(dtype)
    (N, P), C, U = depths.shape, intrinsics.shape[0], len(pairs)
    if U == 0:
        raise ValueError("Need at least one image pair")
    # Depth coefficients per image: max_i r_i + 1 (theta_i has r_i + 1, padded to the largest).
    n_theta = 0 if depth_basis is None else depth_basis.shape[-1]
    if depth_basis is not None and (depth_basis.shape[:2] != (N, P) or n_theta == 0):
        raise ValueError("depth_basis must be [N, P, n_theta] with n_theta >= 1 (the last column the log scale)")
    basis = depth_basis.to(device, dtype) if n_theta else None
    valid_source = source_valid & torch.isfinite(depths) & (depths > 0)
    depths = torch.where(valid_source, depths, torch.zeros_like(depths))
    all_depths, all_valid, all_basis, P_all = depths, valid_source, basis, P  # for the output
    if 0 < config.edge_samples < P:
        # A fixed random subset of the real edges of each image (padded ones sort last).
        generator = torch.Generator().manual_seed(config.edge_seed)
        keys = torch.rand((N, P), generator=generator, dtype=torch.float64).to(device)
        keep = torch.where(valid_source, keys, keys + 2).argsort(1)[:, : config.edge_samples]
        pixels = pixels.gather(1, keep[..., None].expand(-1, -1, 2))
        depths, valid_source = depths.gather(1, keep), valid_source.gather(1, keep)
        if n_theta:
            basis = basis.gather(1, keep[..., None].expand(-1, -1, n_theta))
        P = config.edge_samples
    directed = torch.cat((pairs, pairs.flip(1)), 0).long().to(device)  # [2U, 2]
    local_size = LOCAL_SIZE + n_theta  # xi_src, xi_tgt, gamma_src, gamma_tgt, theta_src
    pairs_per_batch = min(config.pair_batch_size * max(1, P_all // P),
                          max(1, config.max_jacobian_entries // (P * local_size)))
    batches = list(torch.split(directed, pairs_per_batch))
    maps = torch.cat((distance_fields[:, None], forward_difference_maps(distance_fields)), 1)
    pixels_h = torch.cat((pixels, torch.ones_like(pixels[..., :1])), -1)  # [N, P, 3]
    camera_index = camera_index.long().to(device)

    # Unknowns: 6 per pose, 1 per camera (log focal length), n_theta per image (theta).
    theta_offset = 6 * N + C
    size = theta_offset + N * n_theta
    active = torch.ones(size, dtype=torch.bool, device=device)
    active[6 * config.reference_image : 6 * config.reference_image + 6] = False
    if not config.optimize_focal:
        active[6 * N : theta_offset] = False
    if n_theta:
        theta_active = (torch.ones((N, n_theta), dtype=torch.bool, device=device) if depth_active is None
                        else depth_active.to(device).bool().clone())
        theta_active[config.reference_image, n_theta - 1] = False  # the scale gauge
        active[theta_offset:] = theta_active.flatten()
    # Scale-free step size: translations relative to the scene scale (median edge depth).
    scene_scale = float(depths[valid_source].median()) if bool(valid_source.any()) else 1.0
    step_weight = torch.ones(size, dtype=torch.float64, device=device)
    step_weight[: 6 * N].view(N, 6)[:, :3] = 1 / max(scene_scale, 1e-12)

    def edge_depths(theta: torch.Tensor, base=None, valid=None, b=None) -> torch.Tensor:
        """Edge depths ``d_0 exp(b^T theta)`` [N, P] of the residual sources, or of the given
        ``base``/``valid``/``b`` (the base depths without a basis)."""
        base, valid, b = ((depths, valid_source, basis) if base is None else (base, valid, b))
        if not n_theta:
            return base
        log_correction = torch.einsum("npm,nm->np", b, theta)
        return torch.where(valid, base * torch.exp(log_correction), torch.zeros_like(base))

    def points(K: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
        """Edge points in their own camera for intrinsics ``K`` [C, 3, 3]."""
        K_inv = torch.linalg.inv(K)[camera_index]  # [N, 3, 3]
        return (pixels_h @ K_inv.transpose(1, 2)) * edge_depths(theta)[..., None]

    def evaluate(T, K, theta, tau, *, jacobian, fixed=None):
        """EPO's cost and, with ``jacobian``, the Gauss-Newton system over all directed pairs.

        With ``fixed`` (the masks and counts of the linearisation), costs are summed over
        those samples. One that left the image costs its distance at the border, which keeps
        the cost continuous (a fixed ``h(tau)`` there is a wall that stalls LM once a sample
        sits on the border); one behind the camera costs ``h(tau)``.
        """
        x = points(K, theta)
        K_image = K[camera_index]
        H = g = None
        if jacobian:
            H = torch.zeros((size, size), dtype=torch.float64, device=device)
            g = torch.zeros(size, dtype=torch.float64, device=device)
        cost = torch.zeros((), dtype=torch.float64, device=device)
        lost_cost = clamped_huber(torch.tensor(tau, dtype=dtype), tau, config.huber_delta)
        linearisation = []
        offsets = torch.arange(6, device=device)
        theta_offsets = torch.arange(n_theta, device=device)
        for b, batch in enumerate(batches):
            s, t = batch.unbind(1)
            terms = edge_pair_terms(
                x[s], valid_source[s], T[s], T[t], K_image[t], image_hw[t], maps[t],
                jacobian=jacobian,
            )
            per_sample = clamped_huber(terms.e, tau, config.huber_delta)
            if fixed is None:
                mask, count = terms.valid, terms.valid.sum(1)
                linearisation.append((mask, count))
            else:
                mask, count = fixed[b]
                per_sample = torch.where(terms.projected, per_sample, lost_cost.to(per_sample))
            inv_count = 1.0 / count.clamp(min=1).to(dtype)  # an empty direction contributes 0
            cost = cost + ((per_sample.double() * mask).sum(1) * inv_count.double()).sum()
            if not jacobian:
                continue
            w = irls_weight(terms.e, tau, config.huber_delta) * mask * inv_count[:, None]
            J = terms.jacobian
            index = [6 * s[:, None] + offsets, 6 * t[:, None] + offsets,
                     (6 * N + camera_index[s])[:, None], (6 * N + camera_index[t])[:, None]]
            if n_theta:  # de/dtheta_src = (de/dlog d) b(p)
                J = torch.cat((J, terms.log_depth[..., None] * basis[s]), -1)
                index.append(theta_offset + n_theta * s[:, None] + theta_offsets)
            index = torch.cat(index, 1)  # [B, local_size]
            H_local = torch.einsum("bpk,bp,bpl->bkl", J, w, J).double()
            g_local = torch.einsum("bpk,bp->bk", J, w * terms.e).double()
            H.index_put_((index[:, :, None].expand(-1, -1, local_size),
                          index[:, None, :].expand(-1, local_size, -1)), H_local, accumulate=True)
            g.index_put_((index,), g_local, accumulate=True)
        if jacobian:
            H, g = H / U, g / U
        return float(cost) / U, linearisation, H, g

    def apply(T, K, theta, delta_full):
        """Poses ``Exp(delta xi) T``, focal lengths ``f exp(delta gamma)``, ``theta + delta theta``."""
        xi = delta_full[: 6 * N].view(N, 6).to(T.dtype)
        T_new = se3_exp(xi.double()).to(T.dtype) @ T
        scale = torch.exp(delta_full[6 * N : theta_offset].to(K.dtype))  # [C], focal correction
        K_new = K.clone()
        K_new[:, 0, 0] *= scale
        K_new[:, 1, 1] *= scale
        theta_new = (theta + delta_full[theta_offset:].view(N, n_theta).to(theta.dtype)
                     if n_theta else theta)
        return T_new, K_new, theta_new

    T = world_to_camera.to(device, dtype).clone()
    K = intrinsics.to(device, dtype).clone()
    theta = (torch.zeros((N, n_theta), dtype=dtype, device=device) if depth_coefficients is None
             else depth_coefficients.to(device, dtype).clone())
    run = CameraLmRun(T, K, 0)
    theta_slots = torch.zeros(size, dtype=torch.bool, device=device)
    theta_slots[theta_offset:] = True
    mu, nu = None, 2.0
    cameras_converged = False
    for iteration in range(config.iterations):
        # EPO's schedule over 2 * clamp_iterations iterations: tau is final from clamp_iterations on.
        tau = graduated_residual_threshold(iteration, 2 * config.clamp_iterations,
                                           config.clamp_start, config.clamp_end)
        clamp_final = math.isclose(tau, config.clamp_end, rel_tol=1e-9)
        depth_free = bool(n_theta) and (cameras_converged
                                        or iteration >= config.depth_start * config.iterations)
        if depth_free and run.depth_free_iteration is None:
            run.depth_free_iteration = iteration
        # Converging at the final clamp frees depth (if any, and not yet free), else stops.
        final = clamp_final and (depth_free or not n_theta)
        step_active = active if depth_free else active & ~theta_slots
        with torch.no_grad():
            E, linearisation, H, g = evaluate(T, K, theta, tau, jacobian=True)
            H, g = H[step_active][:, step_active], g[step_active]
            d = H.diagonal().clamp(min=1e-12 * float(H.diagonal().max().clamp(min=1e-300)))
            if mu is None:
                mu = config.initial_damping
            accepted, E_trial, step = False, E, math.inf
            for _ in range(config.max_step_attempts):
                factor, info = torch.linalg.cholesky_ex(H + torch.diag(mu * d))
                if int(info):
                    mu, nu = mu * nu, nu * 2
                    continue
                delta = -torch.cholesky_solve(g[:, None], factor)[:, 0]
                delta_full = torch.zeros(size, dtype=torch.float64, device=device)
                delta_full[step_active] = delta
                T_trial, K_trial, theta_trial = apply(T, K, theta, delta_full)
                E_trial, _, _, _ = evaluate(T_trial, K_trial, theta_trial, tau, jacobian=False,
                                            fixed=linearisation)
                predicted = 0.5 * float(delta @ (mu * d * delta - g))
                gain = (E - E_trial) / max(predicted, 1e-300)
                if gain > 0:
                    T, K, theta = T_trial, K_trial, theta_trial
                    mu = max(mu * max(1 / 3, 1 - (2 * gain - 1) ** 3), config.min_damping)
                    nu = 2.0
                    accepted = True
                    step = float((delta_full * step_weight).abs().max())
                    break
                mu, nu = mu * nu, nu * 2
        run.iterations_completed = iteration + 1
        if iteration == 0:
            run.costs.append(E)  # the starting cost, as EPO's list_loss[0]
        run.costs.append(E_trial if accepted else E)
        _LOGGER.info("LM edges %d/%d%s: cost %.6g -> %.6g, clamp %.2f px, damping %.3g, %s.",
                     iteration + 1, config.iterations,
                     (" joint" if depth_free else " cameras") if n_theta else "",
                     E, E_trial if accepted else E, tau, mu,
                     f"accepted, step {step:.2g}" if accepted else "no accepted step")
        # Converged: no step accepted, or an accepted step below the tolerance (a small cost
        # decrease alone is not, as it may only mean a large damping).
        converged = clamp_final and (not accepted or step <= config.step_tolerance)
        if converged and final:
            break
        if converged and n_theta:
            cameras_converged = True  # free depth from the next iteration
        if not accepted:
            mu, nu = None, 2.0  # the cost changes with the clamp or the unknowns; restart the damping
    run.world_to_camera = T.to(world_to_camera.dtype)
    run.intrinsics = K.to(intrinsics.dtype)
    if n_theta:
        run.depth_coefficients = theta.to(output_dtype if depth_coefficients is None
                                          else depth_coefficients.dtype)
    run.depths = edge_depths(theta, all_depths, all_valid, all_basis).to(output_dtype)  # all edges
    run.processing_seconds = time.perf_counter() - start
    return run
