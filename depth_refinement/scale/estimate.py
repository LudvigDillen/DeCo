"""Per-pair scale observations from triangulated and monocular depth."""

from __future__ import annotations

import time
from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping

import numpy as np

from depth_refinement.scale.depth_filter import DepthFilteredPair


@dataclass(frozen=True)
class PairScaleEstimate:
    depth_filtered_pair: DepthFilteredPair
    match_indices: np.ndarray
    scale_observations_a: np.ndarray
    scale_observations_b: np.ndarray
    relative_disagreements: np.ndarray
    pair_scale: float
    processing_seconds: float

    def __len__(self) -> int:
        return len(self.match_indices)


@dataclass(frozen=True)
class ScaleDistribution:
    count: int
    q25: float
    median: float
    q75: float
    mad: float


@dataclass(frozen=True)
class SceneScaleEstimate:
    pair_estimates: tuple[PairScaleEstimate, ...]
    pair_distribution: ScaleDistribution
    per_image: Mapping[int, ScaleDistribution]
    processing_seconds: float

    @property
    def scene_scale(self) -> float:
        return self.pair_distribution.median


def _distribution(values: np.ndarray) -> ScaleDistribution:
    q25, median, q75 = np.percentile(values, [25, 50, 75])
    return ScaleDistribution(
        count=len(values),
        q25=float(q25),
        median=float(median),
        q75=float(q75),
        mad=float(np.median(np.abs(values - median))),
    )


def estimate_pair_scale(depth_filtered_pair: DepthFilteredPair) -> PairScaleEstimate:
    """Form two scale observations per valid match and take their median."""
    start = time.perf_counter()
    match_indices = np.flatnonzero(depth_filtered_pair.valid_mask)
    if not len(match_indices):
        raise ValueError("Cannot estimate pair scale without valid depth matches")

    triangulated = depth_filtered_pair.triangulated_pair
    scales_a = (
        depth_filtered_pair.monocular_depths_a[match_indices]
        / triangulated.depths_a[match_indices]
    )
    scales_b = (
        depth_filtered_pair.monocular_depths_b[match_indices]
        / triangulated.depths_b[match_indices]
    )
    if not np.isfinite(scales_a).all() or not np.isfinite(scales_b).all():
        raise ValueError("Scale observations must be finite")
    if np.any(scales_a <= 0) or np.any(scales_b <= 0):
        raise ValueError("Scale observations must be positive")

    relative_disagreements = np.abs(scales_a - scales_b) / (
        0.5 * (scales_a + scales_b)
    )
    pair_scale = float(np.median(np.concatenate((scales_a, scales_b))))
    for values in (match_indices, scales_a, scales_b, relative_disagreements):
        values.setflags(write=False)

    return PairScaleEstimate(
        depth_filtered_pair=depth_filtered_pair,
        match_indices=match_indices,
        scale_observations_a=scales_a,
        scale_observations_b=scales_b,
        relative_disagreements=relative_disagreements,
        pair_scale=pair_scale,
        processing_seconds=time.perf_counter() - start,
    )


def aggregate_scene_scale(
    pair_estimates: list[PairScaleEstimate],
) -> SceneScaleEstimate:
    """Estimate one scene scale with one equally weighted vote per pair."""
    start = time.perf_counter()
    if not pair_estimates:
        raise ValueError("Cannot estimate scene scale without valid pairs")

    pair_scales = np.asarray(
        [estimate.pair_scale for estimate in pair_estimates], dtype=np.float64
    )
    if not np.isfinite(pair_scales).all() or np.any(pair_scales <= 0):
        raise ValueError("Pair scales must be positive and finite")

    observations_by_image: dict[int, list[np.ndarray]] = {}
    for estimate in pair_estimates:
        pair = estimate.depth_filtered_pair.triangulated_pair.feature_matches.pair
        observations_by_image.setdefault(pair.image_id_a, []).append(
            estimate.scale_observations_a
        )
        observations_by_image.setdefault(pair.image_id_b, []).append(
            estimate.scale_observations_b
        )
    per_image = {
        image_id: _distribution(np.concatenate(observations))
        for image_id, observations in observations_by_image.items()
    }

    return SceneScaleEstimate(
        pair_estimates=tuple(pair_estimates),
        pair_distribution=_distribution(pair_scales),
        per_image=MappingProxyType(per_image),
        processing_seconds=time.perf_counter() - start,
    )
