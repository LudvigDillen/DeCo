"""Per-image correction of VGGT-Omega depth in the span of its own features.

VGGT-Omega's depth head ends in a 1x1 convolution, so its log-depth is linear
in the features ``f`` entering that layer. We keep the features fixed and add a
per-image linear correction,

    log d = log d_base + beta^T z + log_scale,

where ``z`` are the image's features whitened by its own mean and covariance.
Whitening makes every coordinate of ``beta`` change log-depth by the same
amount and leaves the correction with zero mean over the image, so ``beta``
shapes the depth map and ``log_scale`` alone rescales it.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


def load_head_features(path: Path, device: torch.device) -> torch.Tensor:
    """Load cached depth-head input features as float32 ``[C, h, w]``."""
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing VGGT-Omega features: {path}. Rebuild the cache with --save_features "
            "(datasets/build_vggt_omega_cache.py)."
        )
    return torch.from_numpy(np.load(path)).to(device=device, dtype=torch.float32)


def whiten_features(
    features: torch.Tensor, rank: int, eigenvalue_floor: float, *, variance_fraction: float = 1.0
) -> torch.Tensor:
    """Project one image's features onto its top principal directions, unit variance each.

    ``features`` is ``[C, h, w]``. Directions whose variance is below
    ``eigenvalue_floor`` times the largest are dropped, since whitening would
    amplify them from mostly storage noise. With ``variance_fraction < 1``, only the
    fewest leading directions that explain that fraction of the variance are kept,
    so the rank differs per image. Returns ``[r, h, w]`` with ``r <= rank``.
    """
    channels, height, width = features.shape
    flat = features.reshape(channels, -1).double()  # [C, hw]
    centered = flat - flat.mean(dim=1, keepdim=True)
    covariance = centered @ centered.T / centered.shape[1]  # [C, C]
    eigenvalues, eigenvectors = torch.linalg.eigh(covariance)  # [C], [C, C] (ascending)
    eigenvalues, eigenvectors = eigenvalues.flip(0), eigenvectors.flip(1)
    keep = int((eigenvalues > eigenvalue_floor * eigenvalues[0]).sum().clamp_max(rank))
    if variance_fraction < 1:
        explained = eigenvalues.clamp_min(0).cumsum(0) / eigenvalues.clamp_min(0).sum()
        keep = min(keep, int((explained < variance_fraction).sum()) + 1)
    projection = eigenvectors[:, :keep] / eigenvalues[:keep].sqrt()  # [C, r]
    whitened = projection.T @ centered  # [r, hw]
    return whitened.float().reshape(-1, height, width)


class PerImageFeatureDepth(nn.Module):
    """Learn ``beta`` and ``log_scale`` per image over fixed whitened features.

    ``whitened_features`` holds one tensor per image, ``[r_i, h, w]``, as returned
    by ``whiten_features``. All images share the grid ``h x w``, but the number of
    retained directions ``r_i`` may differ, because the eigenvalue floor drops a
    different number of directions in each image. The correction lives on the
    grid and is resampled bilinearly to whatever depth resolution it is applied to.
    """

    def __init__(self, whitened_features: list[torch.Tensor]) -> None:
        super().__init__()
        if not whitened_features:
            raise ValueError("Need whitened features for at least one image")
        grid_size = whitened_features[0].shape[1:]
        if any(features.shape[1:] != grid_size for features in whitened_features):
            raise ValueError("All images must share one feature grid size")
        # Stack all images into one [N, r_max, h, w] tensor so the correction is
        # a single batched product. Image i fills only its first r_i channels;
        # the rest are zero, so their coefficients get no gradient and stay at
        # zero. Each image is therefore still optimized over exactly r_i directions.
        max_rank = max(features.shape[0] for features in whitened_features)
        device = whitened_features[0].device
        bank = torch.zeros((len(whitened_features), max_rank, *grid_size), device=device)
        for index, features in enumerate(whitened_features):
            bank[index, : features.shape[0]] = features
        self.register_buffer("features", bank)  # [N, r_max, h, w]
        self.retained_ranks = tuple(features.shape[0] for features in whitened_features)
        self.beta = nn.Parameter(torch.zeros((len(whitened_features), max_rank), device=device))
        self.log_scale = nn.Parameter(torch.zeros(len(whitened_features), device=device))

    def log_corrections(self) -> torch.Tensor:
        """Return each image's log-depth correction on the feature grid, ``[N, h, w]``."""
        shape_correction = torch.einsum("nr,nrhw->nhw", self.beta, self.features)
        return shape_correction + self.log_scale[:, None, None]

    def refine(self, base_depths: torch.Tensor, valid_masks: torch.Tensor) -> torch.Tensor:
        """Return corrected depths on the base depths' grid, ``[N, H, W]``."""
        if base_depths.ndim != 3 or base_depths.shape != valid_masks.shape:
            raise ValueError("base_depths and valid_masks must both be [N,H,W]")
        log_correction = resample_correction(self.log_corrections(), base_depths.shape[-2:])
        valid = valid_masks & torch.isfinite(base_depths) & (base_depths > 0)
        corrected = base_depths * torch.exp(log_correction)
        return torch.where(valid, corrected, torch.zeros_like(corrected))

    def identity_penalty(self) -> torch.Tensor:
        """Mean squared log-depth correction over each image's feature grid.

        Whitened features have zero mean and identity covariance per image, so
        this equals ``|beta|^2 + log_scale^2`` averaged over images.
        """
        return (self.beta.square().sum(dim=1) + self.log_scale.square()).mean()


def resample_correction(log_corrections: torch.Tensor, size) -> torch.Tensor:
    """Bilinearly resample ``[N, h, w]`` corrections covering the whole image to ``size``."""
    # The feature grid spans the full image without cropping, so pixel centres
    # map with align_corners=False. Antialiasing only matters when shrinking.
    return F.interpolate(
        log_corrections[:, None], tuple(size), mode="bilinear", align_corners=False,
        antialias=True,
    )[:, 0]
