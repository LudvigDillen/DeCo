"""Pixel-wise affine optimization of a scene's monocular depth maps."""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

import numpy as np
import torch
import torch.nn.functional as F
from depth_refinement.optimization.sampling import pixel_grid
from depth_refinement.optimization.schedules import graduated_residual_threshold, normal_loss_weight

from depth_refinement.optimization.baselines import PerImageDepthAffine
from depth_refinement.optimization.features import (
    PerImageFeatureDepth,
    load_head_features,
    resample_correction,
    whiten_features,
)
from depth_refinement.optimization.lm import levenberg_marquardt_feature_depth
from depth_refinement.optimization.mlp import (
    PerImageDepthMLP,
    fixed_normalized_camera_points,
)
from depth_refinement.optimization.normals import (
    camera_rays,
    depth_normals,
    load_moge_reference_normals,
    normal_depth_continuity_mask,
    normal_preservation_loss,
)
from depth_refinement.optimization.residuals import (
    calculate_directed_pairs,
    downsample_depth_bank,
    multiview_depth_residuals,
    should_update_directed_pairs,
)

if TYPE_CHECKING:
    from depth_refinement.data import DepthScene, PoseSet


_LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class DepthOptimizerConfig:
    iterations: int = 500
    learning_rate: float = 1e-3
    identity_weight: float = 1e-3
    normal_weight: float = 0.0
    normal_source: str = "depth"
    normal_max_relative_jump: float = 0.05
    residual_threshold: float = 0.1
    graduated_nonconvexity: bool = False
    graduated_threshold_start: float = 0.20
    graduated_threshold_end: float = 0.10
    minimum_valid_fraction: float = 0.25
    pair_update_interval: int = 100
    pair_batch_size: int = 8
    pairs_per_iteration: int = 64
    log_interval: int = 25
    random_seed: int = 0
    parameterization: str = "dense-affine"
    loss: str = "mse"
    huber_delta: float = 0.05
    snapshot_interval: int = 100
    excluded_pairs: tuple[tuple[int, int], ...] = ()
    # vggt-features only: retained whitened feature directions per image, and
    # the relative variance below which a direction is dropped as noise.
    feature_rank: int = 256
    feature_eigenvalue_floor: float = 1e-6
    # Below 1, keep per image only the leading directions explaining this variance fraction.
    feature_variance_fraction: float = 1.0
    # "adam", or "lm": Levenberg-Marquardt on truncated squared log-depth residuals
    # (vggt-features only, no normal term yet; see optimization/lm.py).
    optimizer: str = "adam"
    lm_iterations: int = 30
    lm_pair_update_interval: int = 10
    lm_max_pairs: int = 512
    lm_initial_damping: float = 1e-3
    lm_max_step_attempts: int = 10


@dataclass(frozen=True)
class DepthSnapshot:
    iteration: int
    depths: torch.Tensor  # [N, H_opt, W_opt], stored on CPU


@dataclass(frozen=True)
class DepthOptimizationHistory:
    image_ids: tuple[int, ...]
    valid_masks: torch.Tensor  # [N, H_opt, W_opt], stored on CPU
    intrinsics: torch.Tensor  # [N, 3, 3], stored on CPU
    snapshots: tuple[DepthSnapshot, ...]


@dataclass(frozen=True)
class DepthOptimizationResult:
    """Optimized low-resolution affine maps and basic run diagnostics."""

    image_ids: tuple[int, ...]
    alpha: torch.Tensor  # [N, H_opt, W_opt], stored on CPU
    beta: torch.Tensor  # [N, H_opt, W_opt], stored on CPU in metres
    optimization_size: tuple[int, int]
    iterations_completed: int
    final_pair_count: int
    processing_seconds: float
    history: DepthOptimizationHistory | None = None
    paired_image_ids: tuple[int, ...] = ()

    def apply(
        self,
        image_id: int,
        depth_m: np.ndarray,
        valid_mask: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Apply the optimized affine map to one full-resolution depth map."""
        try:
            image_index = self.image_ids.index(image_id)
        except ValueError as error:
            raise KeyError(
                f"No optimized depth parameters for image {image_id}"
            ) from error

        height, width = depth_m.shape
        correction = torch.stack(
            (self.alpha[image_index], self.beta[image_index]), dim=0
        )[None]  # [1, 2, H_opt, W_opt]
        correction = F.interpolate(
            correction,
            (height, width),
            mode="bilinear",
            align_corners=False,
        )[0]  # [2, H, W]
        alpha_full, beta_full = correction.unbind(dim=0)  # each [H, W]
        depth = torch.as_tensor(depth_m, dtype=torch.float32)  # [H, W]
        refined = depth * alpha_full + beta_full  # [H, W]
        refined_np = refined.numpy()
        refined_valid = (
            np.asarray(valid_mask, dtype=bool)
            & np.isfinite(refined_np)
            & (refined_np > 0)
        )
        refined_np = np.where(refined_valid, refined_np, 0).astype(np.float32)
        return refined_np, refined_valid

    def refine_map(
        self,
        image_id: int,
        base_depths: torch.Tensor,
        valid_masks: torch.Tensor,
        intrinsics: torch.Tensor,
        *,
        device: str | torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply the dense affine maps on the selected Torch device."""
        del intrinsics
        try:
            image_index = self.image_ids.index(image_id)
        except ValueError as error:
            raise KeyError(
                f"No optimized depth parameters for image {image_id}"
            ) from error
        target_device = torch.device(device)
        depths = torch.as_tensor(
            base_depths, device=target_device, dtype=torch.float32
        )
        masks = torch.as_tensor(valid_masks, device=target_device).bool()
        correction = torch.stack(
            (self.alpha[image_index], self.beta[image_index]), dim=0
        )[None].to(target_device)  # [1, 2, H_opt, W_opt]
        correction = F.interpolate(
            correction,
            depths.shape,
            mode="bilinear",
            align_corners=False,
        )[0]  # [2, H, W]
        refined = depths * correction[0] + correction[1]  # [H, W]
        refined_valid = masks & torch.isfinite(refined) & (refined > 0)
        return torch.where(refined_valid, refined, torch.zeros_like(refined)), refined_valid


@dataclass(frozen=True)
class MlpDepthOptimizationResult:
    """Trained image-specific MLPs and their coordinate normalization."""

    image_ids: tuple[int, ...]
    model: PerImageDepthMLP
    coordinate_centers: torch.Tensor  # [N, 3], kept on the optimization device
    coordinate_scales: torch.Tensor  # [N], kept on the optimization device
    optimization_size: tuple[int, int]
    iterations_completed: int
    final_pair_count: int
    processing_seconds: float
    history: DepthOptimizationHistory | None = None
    paired_image_ids: tuple[int, ...] = ()

    def refine_samples(
        self,
        image_id: int,
        base_depths: torch.Tensor,
        valid_masks: torch.Tensor,
        pixels_xy: torch.Tensor,
        intrinsics: torch.Tensor,
        *,
        device: str | torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Refine arbitrary pixels using their fixed original camera-space XYZ."""
        try:
            image_index = self.image_ids.index(image_id)
        except ValueError as error:
            raise KeyError(f"No MLP depth parameters for image {image_id}") from error
        target_device = torch.device(device)
        self.model.to(target_device)
        dtype = next(self.model.parameters()).dtype
        depths = torch.as_tensor(base_depths, device=target_device, dtype=dtype)
        masks = torch.as_tensor(valid_masks, device=target_device).bool()
        pixels = torch.as_tensor(pixels_xy, device=target_device, dtype=dtype)
        matrix = torch.as_tensor(intrinsics, device=target_device, dtype=dtype)
        if pixels.shape != depths.shape + (2,) or masks.shape != depths.shape:
            raise ValueError("pixels_xy must be depth_shape + (2,), with an equal mask")

        flat_depths = depths.reshape(-1)  # [L]
        flat_pixels = pixels.reshape(-1, 2)  # [L, 2]
        valid = masks.reshape(-1) & torch.isfinite(flat_depths)  # [L]
        valid &= (flat_depths > 0) & torch.isfinite(flat_pixels).all(dim=-1)
        safe_depths = torch.where(valid, flat_depths, torch.zeros_like(flat_depths))
        safe_pixels = torch.where(valid[:, None], flat_pixels, torch.zeros_like(flat_pixels))
        pixels_h = torch.cat(
            (safe_pixels, torch.ones_like(safe_depths[:, None])), dim=-1
        )  # [L, 3]
        rays = torch.linalg.solve(matrix, pixels_h.T).T  # [L, 3]
        points = rays * safe_depths[:, None]  # [L, 3]
        center = self.coordinate_centers[image_index].to(target_device)  # [3]
        scale = self.coordinate_scales[image_index].to(target_device)  # []
        normalized = (points - center) / scale  # [L, 3]
        normalized = torch.where(valid[:, None], normalized, torch.zeros_like(normalized))
        indices = torch.tensor([image_index], device=target_device)
        log_correction = self.model.log_correction(
            normalized[None], indices
        )[0]  # [L]
        refined = safe_depths * torch.exp(log_correction)  # [L]
        refined = torch.where(valid, refined, torch.zeros_like(refined))
        return refined.reshape(depths.shape), valid.reshape(depths.shape)

    def refine_map(
        self,
        image_id: int,
        base_depths: torch.Tensor,
        valid_masks: torch.Tensor,
        intrinsics: torch.Tensor,
        *,
        device: str | torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Refine a complete depth map on the selected Torch device."""
        height, width = base_depths.shape
        pixels_xy = pixel_grid(height, width, device=device, dtype=torch.long)  # [H,W,2]
        return self.refine_samples(
            image_id,
            base_depths,
            valid_masks,
            pixels_xy,
            intrinsics,
            device=device,
        )


@dataclass(frozen=True)
class BaselineDepthOptimizationResult:
    """One scale and optional shift per image, applied along pixel rays."""

    image_ids: tuple[int, ...]
    parameterization: str
    scales: torch.Tensor  # [N], stored on CPU
    shifts: torch.Tensor  # [N], metres for affine; inverse metres for inverse-affine
    optimization_size: tuple[int, int]
    iterations_completed: int
    final_pair_count: int
    processing_seconds: float
    history: DepthOptimizationHistory | None = None
    paired_image_ids: tuple[int, ...] = ()

    def refine_map(
        self,
        image_id: int,
        base_depths: torch.Tensor,
        valid_masks: torch.Tensor,
        intrinsics: torch.Tensor,
        *,
        device: str | torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply the learned scalar correction at any output resolution."""
        del intrinsics
        try:
            image_index = self.image_ids.index(image_id)
        except ValueError as error:
            raise KeyError(f"No baseline depth parameters for image {image_id}") from error
        depths = torch.as_tensor(base_depths, device=device, dtype=torch.float32)
        masks = torch.as_tensor(valid_masks, device=device).bool()
        scale = self.scales[image_index].to(device)
        shift = self.shifts[image_index].to(device)
        valid = masks & torch.isfinite(depths) & (depths > 0)
        if self.parameterization == "baseline-inverse-affine":
            safe_depths = torch.where(valid, depths, torch.zeros_like(depths))
            denominator = scale + shift * safe_depths
            valid = valid & torch.isfinite(denominator) & (
                denominator > torch.finfo(depths.dtype).eps
            )
            safe_denominator = torch.where(
                valid, denominator, torch.ones_like(denominator)
            )
            refined = safe_depths / safe_denominator
        else:
            refined = scale * depths + shift
        valid &= torch.isfinite(refined) & (refined > 0)
        return torch.where(valid, refined, torch.zeros_like(refined)), valid


@dataclass(frozen=True)
class FeatureDepthOptimizationResult:
    """Per-image log-depth corrections on the VGGT-Omega feature grid."""

    image_ids: tuple[int, ...]
    log_corrections: torch.Tensor  # [N, h, w], stored on CPU
    beta: torch.Tensor  # [N, r], stored on CPU
    log_scales: torch.Tensor  # [N], stored on CPU
    retained_ranks: tuple[int, ...]
    optimization_size: tuple[int, int]
    iterations_completed: int
    final_pair_count: int
    processing_seconds: float
    history: DepthOptimizationHistory | None = None
    paired_image_ids: tuple[int, ...] = ()

    def refine_map(
        self,
        image_id: int,
        base_depths: torch.Tensor,
        valid_masks: torch.Tensor,
        intrinsics: torch.Tensor,
        *,
        device: str | torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Resample the correction to the depth's resolution and apply it."""
        del intrinsics
        try:
            image_index = self.image_ids.index(image_id)
        except ValueError as error:
            raise KeyError(f"No feature depth parameters for image {image_id}") from error
        depths = torch.as_tensor(base_depths, device=device, dtype=torch.float32)
        masks = torch.as_tensor(valid_masks, device=device).bool()
        log_correction = resample_correction(
            self.log_corrections[image_index : image_index + 1].to(device), depths.shape
        )[0]  # [H, W]
        refined = depths * torch.exp(log_correction)
        valid = masks & torch.isfinite(refined) & (refined > 0)
        return torch.where(valid, refined, torch.zeros_like(refined)), valid


class DepthRefinementResult(Protocol):
    """Common interface implemented by all depth refinement results."""

    optimization_size: tuple[int, int]
    iterations_completed: int
    final_pair_count: int
    processing_seconds: float
    history: DepthOptimizationHistory | None
    paired_image_ids: tuple[int, ...]

    def refine_map(
        self,
        image_id: int,
        base_depths: torch.Tensor,
        valid_masks: torch.Tensor,
        intrinsics: torch.Tensor,
        *,
        device: str | torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]: ...


@dataclass(frozen=True)
class _OptimizationRun:
    iterations_completed: int
    final_pair_count: int
    paired_image_indices: tuple[int, ...]
    processing_seconds: float
    snapshots: tuple[DepthSnapshot, ...]


def _validate_config(config: DepthOptimizerConfig) -> None:
    if config.iterations < 1:
        raise ValueError("iterations must be positive")
    if config.learning_rate <= 0:
        raise ValueError("learning_rate must be positive")
    if config.identity_weight < 0:
        raise ValueError("identity_weight must be non-negative")
    if config.normal_weight < 0:
        raise ValueError("normal_weight must be non-negative")
    if config.normal_source not in {"depth", "moge"}:
        raise ValueError("normal_source must be depth or moge")
    if not math.isfinite(config.normal_max_relative_jump) or config.normal_max_relative_jump < 0:
        raise ValueError("normal_max_relative_jump must be finite and non-negative")
    if not 0 < config.residual_threshold < 2:
        raise ValueError("residual_threshold must be in (0, 2)")
    if not 0 < config.graduated_threshold_end <= config.graduated_threshold_start < 2:
        raise ValueError("graduated thresholds must satisfy 0 < end <= start < 2")
    if not 0 < config.minimum_valid_fraction <= 1:
        raise ValueError("minimum_valid_fraction must be in (0, 1]")
    if config.pair_update_interval < 1:
        raise ValueError("pair_update_interval must be positive")
    if config.pair_batch_size < 1:
        raise ValueError("pair_batch_size must be positive")
    if config.pairs_per_iteration < 1:
        raise ValueError("pairs_per_iteration must be positive")
    if config.log_interval < 1:
        raise ValueError("log_interval must be positive")
    if config.parameterization not in {
        "dense-affine", "point-mlp", "baseline-z-mlp",
        "baseline-scale", "baseline-affine", "baseline-inverse-affine", "vggt-features",
    }:
        raise ValueError("Unknown depth parameterization: " + config.parameterization)
    if config.feature_rank < 0:
        raise ValueError("feature_rank must be non-negative (0 keeps only the per-image scale)")
    if not 0 <= config.feature_eigenvalue_floor < 1:
        raise ValueError("feature_eigenvalue_floor must be in [0, 1)")
    if not 0 < config.feature_variance_fraction <= 1:
        raise ValueError("feature_variance_fraction must be in (0, 1]")
    if config.loss not in {"mse", "l1", "huber"}:
        raise ValueError("Unknown depth loss: " + config.loss)
    if config.huber_delta <= 0:
        raise ValueError("huber_delta must be positive")
    if config.snapshot_interval < 0:
        raise ValueError("snapshot_interval must be non-negative")
    if config.optimizer not in {"adam", "lm"}:
        raise ValueError("optimizer must be adam or lm")
    if config.optimizer == "lm":
        if config.parameterization != "vggt-features":
            raise ValueError("The LM optimizer supports only the vggt-features parameterization")
        if config.normal_weight > 0:
            raise ValueError("The LM optimizer has no normal term yet; pass a normal weight of 0")
        if min(config.lm_iterations, config.lm_pair_update_interval, config.lm_max_pairs,
               config.lm_max_step_attempts) < 1:
            raise ValueError("LM iteration, pair and step-attempt counts must be positive")
        if config.lm_initial_damping <= 0:
            raise ValueError("lm_initial_damping must be positive")


def _depth_residual_loss(
    residuals: torch.Tensor, config: DepthOptimizerConfig
) -> torch.Tensor:
    if config.loss == "mse":
        return residuals.square()
    if config.loss == "l1":
        return residuals.abs()
    return 2 * F.huber_loss(
        residuals,
        torch.zeros_like(residuals),
        reduction="none",
        delta=config.huber_delta,
    )


def _optimization_residual_threshold(
    config: DepthOptimizerConfig, iteration: int
) -> float:
    if not config.graduated_nonconvexity:
        return config.residual_threshold
    return graduated_residual_threshold(
        iteration, config.iterations,
        config.graduated_threshold_start, config.graduated_threshold_end,
    )


def _optimization_history(
    image_ids: tuple[int, ...],
    valid_masks: torch.Tensor,
    intrinsics: torch.Tensor,
    run: _OptimizationRun,
) -> DepthOptimizationHistory | None:
    if not run.snapshots:
        return None
    return DepthOptimizationHistory(
        image_ids=image_ids,
        valid_masks=valid_masks.detach().cpu(),
        intrinsics=intrinsics.detach().cpu(),
        snapshots=run.snapshots,
    )


def _size_for_long_side(
    height: int, width: int, max_resolution: int
) -> tuple[int, int]:
    if max_resolution < 1:
        raise ValueError("max_resolution must be positive")
    scale = min(1.0, max_resolution / max(height, width))
    return max(1, round(height * scale)), max(1, round(width * scale))


def _optimize_depth_parameters(
    current_depths: Callable[[], torch.Tensor],
    identity_penalty: Callable[[], torch.Tensor],
    parameters: Iterable[torch.nn.Parameter],
    valid_masks: torch.Tensor,
    intrinsics: torch.Tensor,
    camera_to_world: torch.Tensor,
    world_to_camera: torch.Tensor,
    *,
    pair_evaluation_size: tuple[int, int],
    config: DepthOptimizerConfig,
    reuse_depth_bank: bool = False,
    normal_reference: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> _OptimizationRun:
    """Optimize any Torch depth parameterization using multi-view residuals."""
    start = time.perf_counter()
    device = valid_masks.device
    optimizer = torch.optim.Adam(tuple(parameters), lr=config.learning_rate)
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=100, gamma=0.8
    )
    generator = torch.Generator(device=device)
    generator.manual_seed(config.random_seed)
    snapshots = []

    def capture_snapshot(iteration: int) -> None:
        snapshots.append(DepthSnapshot(iteration, current_depths().detach().cpu()))

    if config.snapshot_interval:
        capture_snapshot(0)

    rays = camera_rays(intrinsics, *valid_masks.shape[-2:]).detach()  # [N, H, W, 3]
    reference_normals = None
    reference_normal_valid = None
    if config.normal_weight > 0:
        initial_depths = current_depths().detach()  # [N, H, W], fixed before optimization
        if config.normal_source == "moge":
            if normal_reference is None:
                raise ValueError("MoGe normal supervision requires cached reference normals")
            reference_normals, reference_normal_valid = normal_reference
            reference_normals = reference_normals.detach()
        else:
            reference_normals, reference_normal_valid = depth_normals(
                initial_depths, valid_masks, rays
            )
        original_count = int(reference_normal_valid.sum())
        reference_normal_valid = reference_normal_valid & normal_depth_continuity_mask(
            initial_depths, valid_masks, config.normal_max_relative_jump
        )  # [N, H-2, W-2], fixed for both normal-reference sources
        retained_count = int(reference_normal_valid.sum())
        _LOGGER.info("Normal reference: %s (%d valid pixels).",
                     config.normal_source, retained_count)
        _LOGGER.info(
            "Normal depth-neighborhood mask: retained %d/%d references (%.1f%%); "
            "max relative jump %.4f (0 disables filtering).",
            retained_count, original_count, 100 * retained_count / max(original_count, 1),
            config.normal_max_relative_jump,
        )

    directed_pairs = torch.empty((0, 2), device=device, dtype=torch.long)  # [0, 2]
    iterations_completed = 0
    for iteration in range(config.iterations):
        # For the MLP, build one differentiable depth bank per iteration. Pair
        # batches backpropagate into a detached leaf, then its accumulated depth
        # gradient is sent through the MLP once below.
        mlp_depths = current_depths() if reuse_depth_bank else None
        batch_depths = (
            mlp_depths.detach().requires_grad_(True)
            if mlp_depths is not None else None
        )
        residual_threshold = _optimization_residual_threshold(config, iteration)
        if should_update_directed_pairs(iteration, config.pair_update_interval):
            selection = calculate_directed_pairs(
                mlp_depths.detach()
                if mlp_depths is not None else current_depths().detach(),
                valid_masks,
                intrinsics,
                camera_to_world,
                world_to_camera,
                minimum_valid_fraction=config.minimum_valid_fraction,
                residual_threshold=residual_threshold,
                evaluation_size=pair_evaluation_size,
                pair_batch_size=config.pair_batch_size,
                rays=(
                    rays if pair_evaluation_size == tuple(valid_masks.shape[-2:])
                    else None
                ),
            )
            directed_pairs = selection.directed_pairs
            if len(selection):
                if config.excluded_pairs:
                    excluded = torch.tensor(config.excluded_pairs, device=device)
                    pair_keys = directed_pairs[:, 0] * len(valid_masks) + directed_pairs[:, 1]
                    excluded_keys = excluded[:, 0] * len(valid_masks) + excluded[:, 1]
                    directed_pairs = directed_pairs[~torch.isin(pair_keys, excluded_keys)]
                _LOGGER.info(
                    "Depth iteration %d: training on %d/%d directed pairs at %dx%d.",
                    iteration,
                    len(directed_pairs),
                    selection.candidate_count,
                    selection.evaluation_size[1],
                    selection.evaluation_size[0],
                )
            if not len(directed_pairs):
                _LOGGER.warning(
                    "Depth optimization skipped: no directed pairs passed the overlap gate."
                )
                break

        sampled_count = min(config.pairs_per_iteration, len(directed_pairs))
        permutation = torch.randperm(
            len(directed_pairs), device=device, generator=generator
        )[:sampled_count]  # [P_sample]
        sampled_pairs = directed_pairs.index_select(0, permutation)  # [P_sample, 2]
        batch_count = math.ceil(sampled_count / config.pair_batch_size)

        optimizer.zero_grad(set_to_none=True)
        residual_square_sum = 0.0
        residual_count = 0
        for pair_start in range(0, sampled_count, config.pair_batch_size):
            pair_batch = sampled_pairs[
                pair_start : pair_start + config.pair_batch_size
            ]  # [P, 2]
            residuals = multiview_depth_residuals(
                batch_depths if batch_depths is not None else current_depths(),
                valid_masks,
                intrinsics,
                camera_to_world,
                world_to_camera,
                pair_batch,
                residual_threshold=residual_threshold,
                rays=rays,
            ).residuals  # [M]
            if residuals.numel() == 0:
                continue
            batch_loss = _depth_residual_loss(residuals, config).mean() / batch_count
            batch_loss.backward()
            residual_square_sum += float(residuals.detach().square().sum())
            residual_count += residuals.numel()

        current_identity_penalty = (
            mlp_depths.new_zeros(())
            if reuse_depth_bank and config.identity_weight == 0
            else identity_penalty()
        )
        current_normal_penalty = current_identity_penalty.new_zeros(())
        if reference_normals is not None:
            current_normal_penalty = normal_preservation_loss(
                batch_depths if batch_depths is not None else current_depths(),
                valid_masks,
                rays,
                reference_normals,
                reference_normal_valid,
            )
        nw = normal_loss_weight(iteration, config.iterations, config.normal_weight)

        regularization = (
            config.identity_weight * current_identity_penalty
            + nw * current_normal_penalty
        )
        if regularization.requires_grad:
            regularization.backward()
        if batch_depths is not None and batch_depths.grad is not None:
            mlp_depths.backward(batch_depths.grad)
        optimizer.step()
        scheduler.step()
        iterations_completed = iteration + 1
        if (
            config.snapshot_interval
            and iterations_completed % config.snapshot_interval == 0
        ):
            capture_snapshot(iterations_completed)

        if iteration % config.log_interval == 0 or iteration + 1 == config.iterations:
            residual_loss = residual_square_sum / max(residual_count, 1)
            _LOGGER.info(
                "Depth iteration %d/%d: residual_mse=%.6g identity=%.6g "
                "normal=%.6g threshold=%.4f valid=%d pairs=%d.",
                iteration + 1,
                config.iterations,
                residual_loss,
                float(current_identity_penalty.detach()),
                float(current_normal_penalty.detach()),
                residual_threshold,
                residual_count,
                sampled_count,
            )

    if (
        config.snapshot_interval
        and snapshots[-1].iteration != iterations_completed
    ):
        capture_snapshot(iterations_completed)
    return _OptimizationRun(
        iterations_completed=iterations_completed,
        final_pair_count=len(directed_pairs),
        paired_image_indices=tuple(sorted(set(directed_pairs.flatten().tolist()))),
        processing_seconds=time.perf_counter() - start,
        snapshots=tuple(snapshots),
    )


def optimize_depth_bank(
    base_depths: torch.Tensor,
    valid_masks: torch.Tensor,
    intrinsics: torch.Tensor,
    camera_to_world: torch.Tensor,
    world_to_camera: torch.Tensor,
    *,
    image_ids: tuple[int, ...],
    pair_evaluation_size: tuple[int, int],
    config: DepthOptimizerConfig = DepthOptimizerConfig(),
    normal_reference: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> DepthOptimizationResult:
    """Optimize one pixel-wise affine depth correction per image."""
    _validate_config(config)
    image_count, height, width = base_depths.shape
    if len(image_ids) != image_count:
        raise ValueError("image_ids must contain one ID per depth map")
    base_depths = base_depths.detach()  # [N, H_opt, W_opt]
    valid_masks = valid_masks.bool()  # [N, H_opt, W_opt]
    alpha = torch.nn.Parameter(torch.ones_like(base_depths))  # [N, H_opt, W_opt]
    beta = torch.nn.Parameter(torch.zeros_like(base_depths))  # [N, H_opt, W_opt]
    valid_base_depths = base_depths.clamp_min(torch.finfo(base_depths.dtype).eps)

    def current_depths() -> torch.Tensor:
        return base_depths * alpha + beta  # [N, H_opt, W_opt]

    def identity_penalty() -> torch.Tensor:
        relative_beta = beta / valid_base_depths  # [N, H_opt, W_opt]
        return (alpha[valid_masks] - 1).square().mean() + relative_beta[
            valid_masks
        ].square().mean()

    run = _optimize_depth_parameters(
        current_depths,
        identity_penalty,
        (alpha, beta),
        valid_masks,
        intrinsics,
        camera_to_world,
        world_to_camera,
        pair_evaluation_size=pair_evaluation_size,
        config=config,
        normal_reference=normal_reference,
    )
    return DepthOptimizationResult(
        image_ids=image_ids,
        alpha=alpha.detach().cpu(),  # [N, H_opt, W_opt]
        beta=beta.detach().cpu(),  # [N, H_opt, W_opt]
        optimization_size=(height, width),
        iterations_completed=run.iterations_completed,
        final_pair_count=run.final_pair_count,
        paired_image_ids=tuple(image_ids[index] for index in run.paired_image_indices),
        processing_seconds=run.processing_seconds,
        history=_optimization_history(image_ids, valid_masks, intrinsics, run),
    )


def optimize_mlp_depth_bank(
    base_depths: torch.Tensor,
    valid_masks: torch.Tensor,
    intrinsics: torch.Tensor,
    camera_to_world: torch.Tensor,
    world_to_camera: torch.Tensor,
    *,
    image_ids: tuple[int, ...],
    pair_evaluation_size: tuple[int, int],
    config: DepthOptimizerConfig = DepthOptimizerConfig(),
    normal_reference: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> MlpDepthOptimizationResult:
    """Optimize one bounded XYZ or Z correction MLP per image."""
    _validate_config(config)
    image_count, height, width = base_depths.shape
    if len(image_ids) != image_count:
        raise ValueError("image_ids must contain one ID per depth map")
    base_depths = base_depths.detach()  # [N, H_opt, W_opt]
    valid_masks = valid_masks.bool()  # [N, H_opt, W_opt]
    normalized_points, centers, scales = fixed_normalized_camera_points(
        base_depths, valid_masks, intrinsics
    )  # [N, H_opt, W_opt, 3], [N, 3], [N]
    model = PerImageDepthMLP(
        image_count,
        device=base_depths.device,
        dtype=base_depths.dtype,
        random_seed=config.random_seed,
        z_only=config.parameterization == "baseline-z-mlp",
    )
    use_bfloat16 = base_depths.is_cuda and torch.cuda.is_bf16_supported(
        including_emulation=False
    )
    _LOGGER.info(
        "Point-MLP (%s input) forward: %s; parameters and depth losses: FP32.",
        "Z" if model.input_dim == 1 else "XYZ",
        "CUDA BF16 autocast" if use_bfloat16 else "FP32",
    )

    def current_depths() -> torch.Tensor:
        return model.refine(
            base_depths, normalized_points, valid_masks
        )  # [N, H_opt, W_opt]

    def identity_penalty() -> torch.Tensor:
        log_correction = model.log_correction(
            normalized_points
        )  # [N, H_opt, W_opt]
        return log_correction[valid_masks].square().mean()

    run = _optimize_depth_parameters(
        current_depths,
        identity_penalty,
        model.parameters(),
        valid_masks,
        intrinsics,
        camera_to_world,
        world_to_camera,
        pair_evaluation_size=pair_evaluation_size,
        config=config,
        reuse_depth_bank=True,
        normal_reference=normal_reference,
    )
    model.zero_grad(set_to_none=True)
    model.eval()
    return MlpDepthOptimizationResult(
        image_ids=image_ids,
        model=model,
        coordinate_centers=centers,
        coordinate_scales=scales,
        optimization_size=(height, width),
        iterations_completed=run.iterations_completed,
        final_pair_count=run.final_pair_count,
        paired_image_ids=tuple(image_ids[index] for index in run.paired_image_indices),
        processing_seconds=run.processing_seconds,
        history=_optimization_history(image_ids, valid_masks, intrinsics, run),
    )


def optimize_baseline_depth_bank(
    base_depths: torch.Tensor,
    valid_masks: torch.Tensor,
    intrinsics: torch.Tensor,
    camera_to_world: torch.Tensor,
    world_to_camera: torch.Tensor,
    *,
    image_ids: tuple[int, ...],
    pair_evaluation_size: tuple[int, int],
    config: DepthOptimizerConfig,
    normal_reference: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> BaselineDepthOptimizationResult:
    """Optimize one per-image scale, with an optional per-image depth shift."""
    _validate_config(config)
    if config.parameterization not in {
        "baseline-scale", "baseline-affine", "baseline-inverse-affine"
    }:
        raise ValueError("Expected a baseline parameterization")
    image_count, height, width = base_depths.shape
    if len(image_ids) != image_count:
        raise ValueError("image_ids must contain one ID per depth map")
    base_depths = base_depths.detach()
    valid_masks = valid_masks.bool()
    model = PerImageDepthAffine(
        image_count,
        config.parameterization,
        device=base_depths.device,
        dtype=base_depths.dtype,
    )

    run = _optimize_depth_parameters(
        lambda: model.refine(base_depths, valid_masks),
        lambda: model.identity_penalty(base_depths, valid_masks),
        model.parameters(),
        valid_masks,
        intrinsics,
        camera_to_world,
        world_to_camera,
        pair_evaluation_size=pair_evaluation_size,
        config=config,
        normal_reference=normal_reference,
    )
    return BaselineDepthOptimizationResult(
        image_ids=image_ids,
        parameterization=config.parameterization,
        scales=model.scales.detach().cpu(),
        shifts=model.shifts.detach().cpu(),
        optimization_size=(height, width),
        iterations_completed=run.iterations_completed,
        final_pair_count=run.final_pair_count,
        paired_image_ids=tuple(image_ids[index] for index in run.paired_image_indices),
        processing_seconds=run.processing_seconds,
        history=_optimization_history(image_ids, valid_masks, intrinsics, run),
    )


def _optimize_feature_depth_lm(
    model: PerImageFeatureDepth,
    base_depths: torch.Tensor,
    valid_masks: torch.Tensor,
    intrinsics: torch.Tensor,
    camera_to_world: torch.Tensor,
    world_to_camera: torch.Tensor,
    *,
    pair_evaluation_size: tuple[int, int],
    config: DepthOptimizerConfig,
) -> _OptimizationRun:
    """Run Levenberg-Marquardt and write the solution into ``model``'s parameters.

    Only the initial and final depths are snapshotted, since LM takes few iterations.
    """
    snapshots = []
    if config.snapshot_interval:
        snapshots.append(DepthSnapshot(0, model.refine(base_depths, valid_masks).detach().cpu()))
    lm_run = levenberg_marquardt_feature_depth(
        base_depths, valid_masks, intrinsics, camera_to_world, world_to_camera,
        model.features, model.retained_ranks,
        pair_evaluation_size=pair_evaluation_size, config=config,
    )
    with torch.no_grad():
        model.beta.copy_(lm_run.theta[:, :-1])
        model.log_scale.copy_(lm_run.theta[:, -1])
    if config.snapshot_interval:
        snapshots.append(DepthSnapshot(
            lm_run.iterations_completed, model.refine(base_depths, valid_masks).detach().cpu()
        ))
    return _OptimizationRun(
        iterations_completed=lm_run.iterations_completed,
        final_pair_count=len(lm_run.directed_pairs),
        paired_image_indices=tuple(sorted(set(lm_run.directed_pairs.flatten().tolist()))),
        processing_seconds=lm_run.processing_seconds,
        snapshots=tuple(snapshots),
    )


def optimize_feature_depth_bank(
    base_depths: torch.Tensor,
    valid_masks: torch.Tensor,
    intrinsics: torch.Tensor,
    camera_to_world: torch.Tensor,
    world_to_camera: torch.Tensor,
    *,
    image_ids: tuple[int, ...],
    pair_evaluation_size: tuple[int, int],
    config: DepthOptimizerConfig,
    normal_reference: tuple[torch.Tensor, torch.Tensor] | None = None,
    head_features: list[torch.Tensor],
) -> FeatureDepthOptimizationResult:
    """Optimize a linear log-depth correction over each image's whitened features."""
    _validate_config(config)
    image_count, height, width = base_depths.shape
    if len(image_ids) != image_count or len(head_features) != image_count:
        raise ValueError("Need one image ID and one feature map per depth map")
    base_depths = base_depths.detach()
    valid_masks = valid_masks.bool()
    model = PerImageFeatureDepth([
        whiten_features(features, config.feature_rank, config.feature_eigenvalue_floor,
                        variance_fraction=config.feature_variance_fraction)
        for features in head_features
    ])
    _LOGGER.info(
        "VGGT-Omega features: %d images on a %dx%d grid; retained whitened directions "
        "min/median/max %d/%d/%d (rank cap %d, eigenvalue floor %.1e, variance fraction %g).",
        image_count, model.features.shape[-1], model.features.shape[-2],
        min(model.retained_ranks), int(np.median(model.retained_ranks)),
        max(model.retained_ranks), config.feature_rank, config.feature_eigenvalue_floor,
        config.feature_variance_fraction,
    )

    if config.optimizer == "lm":
        run = _optimize_feature_depth_lm(
            model, base_depths, valid_masks, intrinsics, camera_to_world, world_to_camera,
            pair_evaluation_size=pair_evaluation_size, config=config,
        )
    else:
        run = _optimize_depth_parameters(
            lambda: model.refine(base_depths, valid_masks),
            model.identity_penalty,
            model.parameters(),
            valid_masks,
            intrinsics,
            camera_to_world,
            world_to_camera,
            pair_evaluation_size=pair_evaluation_size,
            config=config,
            normal_reference=normal_reference,
        )
    return FeatureDepthOptimizationResult(
        image_ids=image_ids,
        log_corrections=model.log_corrections().detach().cpu(),
        beta=model.beta.detach().cpu(),
        log_scales=model.log_scale.detach().cpu(),
        retained_ranks=model.retained_ranks,
        optimization_size=(height, width),
        iterations_completed=run.iterations_completed,
        final_pair_count=run.final_pair_count,
        paired_image_ids=tuple(image_ids[index] for index in run.paired_image_indices),
        processing_seconds=run.processing_seconds,
        history=_optimization_history(image_ids, valid_masks, intrinsics, run),
    )


def optimize_scene_depths(
    scene: DepthScene,
    poses: PoseSet,
    *,
    device: torch.device,
    optimization_max_resolution: int = 256,
    pair_evaluation_max_resolution: int = 64,
    keep_depths_loaded: bool = False,
    config: DepthOptimizerConfig = DepthOptimizerConfig(),
) -> DepthRefinementResult:
    """Load a scene into a low-resolution depth bank and optimize it."""
    frames = list(scene)
    if not frames:
        raise ValueError("Cannot optimize an empty scene")
    height, width = frames[0].height, frames[0].width
    if any((frame.height, frame.width) != (height, width) for frame in frames):
        raise ValueError(
            "Depth optimization currently requires one common image resolution"
        )

    optimization_size = _size_for_long_side(height, width, optimization_max_resolution)
    pair_evaluation_size = _size_for_long_side(
        optimization_size[0], optimization_size[1], pair_evaluation_max_resolution
    )
    depth_parts = []
    mask_parts = []
    intrinsic_parts = []
    normal_parts = []
    for frame in frames:
        depth_m, valid_mask = frame.load_depth()
        one_depth = torch.as_tensor(depth_m, device=device, dtype=torch.float32)[
            None
        ]  # [1, H, W]
        one_mask = torch.as_tensor(valid_mask, device=device)[None]  # [1, H, W]
        one_intrinsics = torch.tensor(
            frame.intrinsics, device=device, dtype=torch.float32
        )[None]  # [1, 3, 3]
        one_bank = downsample_depth_bank(
            one_depth,
            one_intrinsics,
            valid_masks=one_mask,
            output_size=optimization_size,
        )
        depth_parts.append(one_bank.depths)  # each [1, H_opt, W_opt]
        mask_parts.append(one_bank.valid_masks)  # each [1, H_opt, W_opt]
        intrinsic_parts.append(one_bank.intrinsics)  # each [1, 3, 3]
        if config.normal_weight > 0 and config.normal_source == "moge":
            normal_parts.append(load_moge_reference_normals(
                scene.cache_dir / "normal" / f"{frame.rgb_path.stem}.npz",
                one_mask,
                camera_rays(one_bank.intrinsics, *optimization_size),
            ))  # each ([1, H_opt-2, W_opt-2, 3], [1, H_opt-2, W_opt-2])
        if not keep_depths_loaded:
            frame.unload_depth()

    base_depths = torch.cat(depth_parts, dim=0)  # [N, H_opt, W_opt]
    valid_masks = torch.cat(mask_parts, dim=0)  # [N, H_opt, W_opt]
    intrinsics = torch.cat(intrinsic_parts, dim=0)  # [N, 3, 3]
    camera_to_world = torch.stack(
        [torch.tensor(poses[f.image_id].camera_to_world, device=device) for f in frames]
    ).to(torch.float32)  # [N, 4, 4]
    world_to_camera = torch.stack(
        [torch.tensor(poses[f.image_id].world_to_camera, device=device) for f in frames]
    ).to(torch.float32)  # [N, 4, 4]

    _LOGGER.info(
        "Optimizing %d depth maps with %s at %dx%d; pair selection at %dx%d on %s.",
        len(frames),
        config.parameterization,
        optimization_size[1],
        optimization_size[0],
        pair_evaluation_size[1],
        pair_evaluation_size[0],
        device,
    )
    optimize_bank = {
        "dense-affine": optimize_depth_bank,
        "point-mlp": optimize_mlp_depth_bank,
        "baseline-z-mlp": optimize_mlp_depth_bank,
        "baseline-scale": optimize_baseline_depth_bank,
        "baseline-affine": optimize_baseline_depth_bank,
        "baseline-inverse-affine": optimize_baseline_depth_bank,
        "vggt-features": optimize_feature_depth_bank,
    }[config.parameterization]
    extra_inputs = {}
    if config.parameterization == "vggt-features":
        extra_inputs["head_features"] = [
            load_head_features(
                scene.cache_dir / "features" / f"{frame.rgb_path.stem}.npy", device
            )  # each [C, h, w]
            for frame in frames
        ]
    result = optimize_bank(
        base_depths,
        valid_masks,
        intrinsics,
        camera_to_world,
        world_to_camera,
        image_ids=tuple(frame.image_id for frame in frames),
        pair_evaluation_size=pair_evaluation_size,
        config=config,
        normal_reference=(
            torch.cat([part[0] for part in normal_parts]),
            torch.cat([part[1] for part in normal_parts]),
        ) if normal_parts else None,
        **extra_inputs,
    )
    _LOGGER.info(
        "Depth optimization finished after %d iterations in %.1fs with %d directed pairs.",
        result.iterations_completed,
        result.processing_seconds,
        result.final_pair_count,
    )
    return result
