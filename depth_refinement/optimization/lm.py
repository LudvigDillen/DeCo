"""Levenberg-Marquardt for the vggt-features depth correction with frozen poses.

Image ``i`` has unknowns ``theta_i = [beta_i; delta_c_i]`` and, on the depth grid,

    log d_i(p) = log d_hat_i(p) + theta_i^T phi_i(p),    phi_i(p) = [z_i(p); 1],

where ``z_i`` are its whitened features resampled to the grid. For a directed pair
``(i -> j)`` and a source pixel ``p``, the residual is the target log-depth, interpolated
bilinearly at the projection ``q``, minus the log of the projected depth ``z``:

    e = L_j(q) - log z.

To first order this equals the symmetric relative residual of the Adam path. The cost
is ``sum min(e^2, tau^2) / (2 |C|) + lambda_beta / 2 * sum |beta_i|^2``, where ``C`` holds
every candidate correspondence, so an outlier costs ``tau^2`` instead of vanishing.
Its Jacobian has two nonzero blocks per residual: ``kappa * phi_i(p)`` for the source and
``phi_j(q)`` for the target, with ``kappa = de_ij / dL_i(p)``.
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, NamedTuple

import torch
import torch.nn.functional as F

from depth_refinement.optimization.normals import camera_rays
from depth_refinement.optimization.residuals import (
    calculate_directed_pairs,
    should_update_directed_pairs,
)
from depth_refinement.optimization.schedules import graduated_residual_threshold

if TYPE_CHECKING:
    from depth_refinement.optimization.optimizer import DepthOptimizerConfig

_LOGGER = logging.getLogger(__name__)


def feature_basis(features: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    """Resample whitened features ``[N, r, h, w]`` to the depth grid and append a ones channel.

    Resampling is linear and maps constants to constants, so ``theta_i^T phi_i`` equals
    the resampled log-correction that ``PerImageFeatureDepth.refine`` applies.
    """
    ones = features.new_ones((features.shape[0], 1, *size))  # [N, 1, H, W], the scale
    if features.shape[1] == 0:  # rank 0: only the per-image scale
        return ones
    resampled = F.interpolate(
        features, tuple(size), mode="bilinear", align_corners=False, antialias=True
    )  # [N, r, H, W]
    return torch.cat((resampled, ones), dim=1)  # [N, r+1, H, W]


class PairTerms(NamedTuple):
    # B is the number of directed pairs
    # HW is the number of pixels in the depth grid
    # r+1 is the number of feature channels plus one for the scale (parameter vector length)
    e: torch.Tensor  # [B, HW], zero where not a candidate. e_ij
    candidates: torch.Tensor  # [B, HW]. the indicator of (i, j, p) in C
    kappa: torch.Tensor | None  # [B, HW], de_ij / dL_i(p)
    phi_j_q: torch.Tensor | None  # [B, r+1, HW], phi_j(q)


def pair_terms(
    L: torch.Tensor,  # [N, H, W]
    valid_masks: torch.Tensor,  # [N, H, W]
    phi: torch.Tensor,  # [N, r+1, H, W]
    rays: torch.Tensor,  # [N, H, W, 3]
    intrinsics: torch.Tensor,  # [N, 3, 3]
    camera_to_world: torch.Tensor,  # [N, 4, 4]
    world_to_camera: torch.Tensor,  # [N, 4, 4]
    pairs: torch.Tensor,  # [B, 2] (source, target)
    *,
    jacobian: bool,
) -> PairTerms:
    """Residuals of one batch of directed pairs and, optionally, their Jacobian factors.
    N is the number of images
    B is the number of directed pairs
    HW is the number of pixels
    r+1 is the number of feature channels plus one for the scale (parameter vector length)
    """
    _, height, width = L.shape
    source, target = pairs.unbind(dim=1)
    batch, pixel_count = len(pairs), height * width
    eps = torch.finfo(L.dtype).eps

    source_valid = valid_masks[source].reshape(batch, pixel_count)
    d_i = torch.exp(torch.where(
        source_valid, L[source].reshape(batch, pixel_count), 0
    ))  # [B, HW]
    x_i = rays[source].reshape(batch, pixel_count, 3) * d_i[..., None]  # [B, HW, 3]
    T_ij = world_to_camera[target] @ camera_to_world[source]  # [B, 4, 4]
    v = x_i @ T_ij[:, :3, :3].transpose(1, 2)  # [B, HW, 3], y - t_ij
    y = v + T_ij[:, None, :3, 3]  # [B, HW, 3]
    z = y[..., 2]
    safe_z = torch.where(z > eps, z, 1)
    K_j = intrinsics[target]  # [B, 3, 3]
    q = (y @ K_j.transpose(1, 2))[..., :2] / safe_z[..., None]  # [B, HW, 2]
    finite = torch.isfinite(q).all(-1)
    in_bounds = finite & (q >= -1e-4).all(-1) & (q[..., 0] <= width - 1 + 1e-4) & (
        q[..., 1] <= height - 1 + 1e-4
    )
    q = torch.stack((q[..., 0].clamp(0, width - 1), q[..., 1].clamp(0, height - 1)), -1)
    q = torch.where(finite[..., None], q, 0)
    size = q.new_tensor((width, height))

    def sample(maps: torch.Tensor, at: torch.Tensor) -> torch.Tensor:
        """Bilinear sample of ``[B, C, H, W]`` at integer-centred pixels ``[B, HW, 2]``."""
        grid = 2 * (at + 0.5) / size - 1
        return F.grid_sample(maps, grid[:, :, None], mode="bilinear", padding_mode="zeros",
                             align_corners=False)[..., 0]  # [B, C, HW]

    target_valid = valid_masks[target]
    L_j = torch.where(target_valid, L[target], 0)  # [B, H, W]
    maps = [L_j[:, None], target_valid[:, None].to(L.dtype)]
    if jacobian:
        maps.append(phi[target])
    sampled = sample(torch.cat(maps, dim=1), q)  # [B, 2 (+ r+1), HW]
    L_j_q = sampled[:, 0]
    target_valid_interp = sampled[:, 1]
    phi_j_q = sampled[:, 2:] if jacobian else None

    candidates = (
        source_valid & in_bounds & (z > eps) & (target_valid_interp >= 1 - 1e-6)
    )
    e = torch.where(candidates, L_j_q - torch.log(safe_z), 0)  # [B, HW]
    if not jacobian:
        return PairTerms(e, candidates, None, None)

    # Exact gradient of the bilinear interpolant of the target log-depth: within a cell,
    # d/dx is the x-difference interpolated along y only, i.e. sampled at x = floor(x).
    delta1_L_j = F.pad(L_j[..., 1:] - L_j[..., :-1], (0, 1))  # [B, H, W]
    delta2_L_j = F.pad(L_j[:, 1:] - L_j[:, :-1], (0, 0, 0, 1))  # [B, H, W]
    dL_dq1 = sample(delta1_L_j[:, None], torch.stack((q[..., 0].floor(), q[..., 1]), -1))
    dL_dq2 = sample(delta2_L_j[:, None], torch.stack((q[..., 0], q[..., 1].floor()), -1))
    # Increasing L_i(p) moves y by v = y - t_ij, which shifts q by J_pi v = (K[:2] v - q v_z) / z.
    dq_dL_i = (v @ K_j[:, :2].transpose(1, 2) - q * v[..., 2:]) / (
        safe_z[..., None]
    )  # [B, HW, 2]
    kappa = (
        dL_dq1[:, 0] * dq_dL_i[..., 0] + dL_dq2[:, 0] * dq_dL_i[..., 1]
        - v[..., 2] / safe_z
    )
    kappa = torch.where(candidates, kappa, 0)
    return PairTerms(e, candidates, kappa, phi_j_q)


@dataclass(frozen=True)
class LmRun:
    theta: torch.Tensor  # [N, r+1]: beta, then delta_c
    iterations_completed: int
    directed_pairs: torch.Tensor  # [P, 2], last selection
    processing_seconds: float


def levenberg_marquardt_feature_depth(
    base_depths: torch.Tensor,  # [N, H, W]
    valid_masks: torch.Tensor,  # [N, H, W]
    intrinsics: torch.Tensor,  # [N, 3, 3]
    camera_to_world: torch.Tensor,  # [N, 4, 4]
    world_to_camera: torch.Tensor,  # [N, 4, 4]
    features: torch.Tensor,  # [N, r, h, w], whitened and zero-padded
    retained_ranks: tuple[int, ...],
    *,
    pair_evaluation_size: tuple[int, int],
    config: DepthOptimizerConfig,
) -> LmRun:
    """Optimize every image's ``theta`` jointly with Levenberg-Marquardt (Nielsen's damping)."""
    start = time.perf_counter()
    device = base_depths.device
    N, height, width = base_depths.shape
    valid_masks = valid_masks & torch.isfinite(base_depths) & (base_depths > 0)
    log_d_hat = torch.log(torch.where(valid_masks, base_depths, 1))
    phi = feature_basis(features, (height, width))  # [N, r+1, H, W]
    r_plus_1 = phi.shape[1]
    rays = camera_rays(intrinsics, height, width)
    theta = base_depths.new_zeros((N, r_plus_1))
    # Zero-padded feature channels never enter a residual; leave them out of the solve.
    active = torch.zeros((N, r_plus_1), dtype=torch.bool, device=device)
    for index, rank in enumerate(retained_ranks):
        active[index, :rank] = True
    active[:, -1] = True  # Δc_i is always active, even at rank 0
    active = active.flatten()
    is_beta = torch.zeros_like(theta, dtype=torch.bool)
    is_beta[:, :-1] = True
    is_beta = is_beta.flatten()[active]
    lambda_beta = config.identity_weight
    generator = torch.Generator(device=device).manual_seed(config.random_seed)

    def L_of(theta: torch.Tensor) -> torch.Tensor:
        return log_d_hat + torch.einsum("nr,nrhw->nhw", theta, phi)

    def evaluate(theta, pairs, tau, *, jacobian, fixed_candidates=None):
        """Truncated-square sum and candidate masks; with ``jacobian``, also H and g.

        With ``fixed_candidates`` (the masks of the linearisation), the sum runs over those
        correspondences, and one that is no longer a candidate costs ``tau^2``, so a
        step is never rewarded for losing correspondences.
        """
        L = L_of(theta)
        cost_sum = L.new_zeros(())
        C_masks = []
        H = g = None
        if jacobian:
            H = L.new_zeros((N, N, r_plus_1, r_plus_1))
            g = L.new_zeros((N, r_plus_1))
        for batch_index, batch_start in enumerate(range(0, len(pairs), config.pair_batch_size)):
            batch = pairs[batch_start : batch_start + config.pair_batch_size]  # TODO is optimized size?
            terms = pair_terms(L, valid_masks, phi, rays, intrinsics, camera_to_world,
                               world_to_camera, batch, jacobian=jacobian)
            squares = terms.e.square().clamp_max(tau**2)
            if fixed_candidates is None:
                mask = terms.candidates
            else:
                mask = fixed_candidates[batch_index]
                squares = torch.where(terms.candidates, squares, tau**2)
            cost_sum = cost_sum + squares[mask].sum()
            C_masks.append(mask)
            if not jacobian:
                continue
            source, target = batch.unbind(dim=1)
            inlier = (terms.candidates & (terms.e.abs() < tau)).to(L.dtype)
            phi_i_p = phi[source].flatten(2)  # [B, r+1, HW]
            phi_j_q = terms.phi_j_q
            kappa_inlier = terms.kappa * inlier
            H.index_put_((source, source), torch.einsum(
                "brl,bsl->brs", phi_i_p * (terms.kappa * kappa_inlier)[:, None], phi_i_p
            ), accumulate=True)
            H.index_put_((target, target), torch.einsum(
                "brl,bsl->brs", phi_j_q * inlier[:, None], phi_j_q
            ), accumulate=True)
            cross = torch.einsum("brl,bsl->brs", phi_i_p * kappa_inlier[:, None], phi_j_q)
            H.index_put_((source, target), cross, accumulate=True)
            H.index_put_((target, source), cross.transpose(1, 2), accumulate=True)
            g.index_add_(0, source, torch.einsum(
                "brl,bl->br", phi_i_p, kappa_inlier * terms.e))
            g.index_add_(0, target, torch.einsum(
                "brl,bl->br", phi_j_q, inlier * terms.e))
        return cost_sum, C_masks, H, g

    def ridge_cost(theta: torch.Tensor) -> torch.Tensor:
        return 0.5 * lambda_beta * theta[:, :-1].square().sum()

    directed_pairs = torch.empty((0, 2), dtype=torch.long, device=device)
    pairs = directed_pairs
    mu, nu = None, 2.0
    iterations_completed = 0
    for iteration in range(config.lm_iterations):
        tau = (
            graduated_residual_threshold(iteration, config.lm_iterations,
                                         config.graduated_threshold_start,
                                         config.graduated_threshold_end)
            if config.graduated_nonconvexity else config.residual_threshold
        )
        if should_update_directed_pairs(iteration, config.lm_pair_update_interval):
            with torch.no_grad():
                selection = calculate_directed_pairs(
                    torch.exp(L_of(theta)) * valid_masks, valid_masks, intrinsics,
                    camera_to_world, world_to_camera,
                    minimum_valid_fraction=config.minimum_valid_fraction,
                    residual_threshold=tau, evaluation_size=pair_evaluation_size,
                    pair_batch_size=config.pair_batch_size,
                    rays=rays if pair_evaluation_size == (height, width) else None,
                )
            directed_pairs = selection.directed_pairs
            if config.excluded_pairs and len(directed_pairs):
                excluded = torch.tensor(config.excluded_pairs, device=device)
                keys = directed_pairs[:, 0] * N + directed_pairs[:, 1]
                directed_pairs = directed_pairs[
                    ~torch.isin(keys, excluded[:, 0] * N + excluded[:, 1])
                ]
            if not len(directed_pairs):
                _LOGGER.warning("LM depth optimization skipped: no directed pairs passed the overlap gate.")
                break
            # A fixed subset keeps the cost identical between a step and its acceptance test.
            order = torch.randperm(len(directed_pairs), device=device, generator=generator)
            pairs = directed_pairs[order[: config.lm_max_pairs]]
            _LOGGER.info("LM iteration %d: using %d/%d directed pairs (%d candidates) at %dx%d.",
                         iteration, len(pairs), len(directed_pairs), selection.candidate_count,
                         width, height)

        with torch.no_grad():
            cost_sum, C_masks, H, g = evaluate(
                theta, pairs, tau, jacobian=True)
            num_C = sum(int(mask.sum()) for mask in C_masks)
            if num_C == 0:
                _LOGGER.warning("LM depth optimization stopped: no candidate correspondences.")
                break
            E = 0.5 * float(cost_sum) / num_C + float(ridge_cost(theta))
            size = N * r_plus_1
            H = H.permute(0, 2, 1, 3).reshape(size, size)[active][:, active]
            H = H.double() / num_C
            g = g.flatten()[active].double() / num_C
            H[is_beta, is_beta] += lambda_beta
            g[is_beta] += lambda_beta * theta.flatten()[active][is_beta].double()
            if mu is None:
                mu = config.lm_initial_damping * float(H.diagonal().max().clamp_min(1e-12))
            accepted = False
            # D = diag(d); Marquardt: d = H.diagonal().clone()
            d = torch.ones(len(H), dtype=H.dtype, device=device)
            for _ in range(config.lm_max_step_attempts):
                damped = H.clone()
                damped.diagonal().add_(mu * d)
                # H + mu * D = LL^T. L is factor.
                factor, info = torch.linalg.cholesky_ex(damped)
                if int(info):
                    mu *= nu
                    nu *= 2
                    continue
                delta = -torch.cholesky_solve(g[:, None], factor)[:, 0]
                theta_trial = theta.clone()
                theta_trial.view(-1)[active] += delta.to(theta.dtype)
                E_trial_sum, _, _, _ = evaluate(theta_trial, pairs, tau, jacobian=False,
                                                fixed_candidates=C_masks)
                E_trial = 0.5 * float(E_trial_sum) / num_C + float(ridge_cost(theta_trial))
                predicted = 0.5 * float(delta @ (mu * d * delta - g))
                gain = (E - E_trial) / max(predicted, 1e-300)
                if gain > 0:
                    theta = theta_trial
                    mu *= max(1 / 3, 1 - (2 * gain - 1) ** 3)
                    nu = 2.0
                    accepted = True
                    break
                mu *= nu
                nu *= 2
        iterations_completed = iteration + 1
        _LOGGER.info(
            "LM iteration %d/%d: cost=%.6g -> %.6g candidates=%d threshold=%.4f "
            "damping=%.3g %s.",
            iteration + 1, config.lm_iterations, E, E_trial if accepted else E,
            num_C, tau, mu, "accepted" if accepted else "no accepted step",
        )
        if not accepted:
            # Converged for this threshold. While the graduated threshold still
            # decreases, the cost changes with it, so continue from fresh damping.
            if not config.graduated_nonconvexity or math.isclose(
                tau, config.graduated_threshold_end, rel_tol=1e-9
            ):
                break
            mu, nu = None, 2.0
    return LmRun(theta, iterations_completed, directed_pairs, time.perf_counter() - start)
