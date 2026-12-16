"""Simple global point-cloud entropy diagnostic."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np
import torch

from depth_refinement.scale.depth_filter import resolve_torch_device


@dataclass(frozen=True)
class GlobalEntropyResult:
    entropy_nats: float
    input_point_count: int
    retained_point_count: int
    radius: float
    device: str
    processing_seconds: float


def compute_global_entropy(
    points: np.ndarray,
    *,
    device: str | torch.device = "auto",
    radius_quantile: float = 0.95,
    radius_multiplier: float = 2.0,
    covariance_regularization: float = 1e-6,
) -> GlobalEntropyResult:
    """Fit one regularized 3D Gaussian after removing distant outliers."""
    start = time.perf_counter()
    points = np.asarray(points)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("points must have shape (N, 3)")
    if len(points) < 2 or not np.isfinite(points).all():
        raise ValueError("At least two finite points are required")
    if not 0 < radius_quantile < 1:
        raise ValueError("radius_quantile must be in (0, 1)")
    if radius_multiplier <= 0:
        raise ValueError("radius_multiplier must be positive")
    if covariance_regularization <= 0:
        raise ValueError("covariance_regularization must be positive")

    compute_device = resolve_torch_device(device)
    with torch.inference_mode():
        points_t = torch.as_tensor(points, dtype=torch.float32, device=compute_device)
        distances = torch.linalg.vector_norm(points_t - points_t.mean(dim=0), dim=1)
        radius = radius_multiplier * torch.quantile(distances, radius_quantile)
        retained = points_t[distances <= radius]
        if len(retained) < 2:
            raise ValueError("Outlier filtering retained fewer than two points")

        centered = retained - retained.mean(dim=0)
        covariance = centered.T @ centered / (len(retained) - 1)
        variance_scale = torch.trace(covariance) / 3
        epsilon = torch.clamp(
            variance_scale * covariance_regularization,
            min=torch.finfo(covariance.dtype).eps,
        )
        covariance = covariance + epsilon * torch.eye(3, device=compute_device)
        sign, log_determinant = torch.linalg.slogdet(covariance)
        if sign.item() <= 0:
            raise ValueError("Regularized covariance is not positive definite")
        entropy = 0.5 * (3 * math.log(2 * math.pi * math.e) + log_determinant)

        entropy_value = float(entropy.item())
        radius_value = float(radius.item())

    return GlobalEntropyResult(
        entropy_nats=entropy_value,
        input_point_count=len(points),
        retained_point_count=len(retained),
        radius=radius_value,
        device=str(compute_device),
        processing_seconds=time.perf_counter() - start,
    )
