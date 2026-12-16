"""Pose-based candidate-pair generation for multi-depth refinement.

Candidate pairs are proposed from camera poses.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Mapping

import numpy as np

from depth_refinement.data import PoseSet


PairKey = tuple[int, int]


def _pair_key(image_id_a: int, image_id_b: int) -> PairKey:
    if image_id_a == image_id_b:
        raise ValueError("A candidate pair must contain two different images")
    return min(image_id_a, image_id_b), max(image_id_a, image_id_b)


@dataclass(frozen=True)
class CandidatePair:
    """One unique unordered pose-based image-pair proposal."""

    image_id_a: int
    image_id_b: int
    camera_center_distance: float
    optical_axis_angle_degrees: float

    def __post_init__(self) -> None:
        if self.image_id_a >= self.image_id_b:
            raise ValueError("CandidatePair image IDs must be stored in increasing order")
        if not np.isfinite(self.camera_center_distance) or self.camera_center_distance < 0:
            raise ValueError("camera_center_distance must be finite and non-negative")
        if not np.isfinite(self.optical_axis_angle_degrees):
            raise ValueError("optical_axis_angle_degrees must be finite")
        if not 0 <= self.optical_axis_angle_degrees <= 180:
            raise ValueError("optical_axis_angle_degrees must be in [0, 180]")

    @property
    def key(self) -> PairKey:
        return self.image_id_a, self.image_id_b


@dataclass(frozen=True)
class CandidatePairGraph:
    """The filtered union of every camera's nearest-neighbor pairs."""

    image_ids: tuple[int, ...]
    pairs: tuple[CandidatePair, ...]
    neighbors_per_image: int
    max_optical_axis_angle_degrees: float
    neighbor_pair_count: int
    angle_rejected_pair_count: int
    build_seconds: float
    neighbors: Mapping[int, tuple[int, ...]] = field(init=False, repr=False)
    pair_by_key: Mapping[PairKey, CandidatePair] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        image_ids = tuple(sorted(self.image_ids))
        if len(image_ids) != len(set(image_ids)):
            raise ValueError("CandidatePairGraph image IDs must be unique")
        image_id_set = set(image_ids)

        pair_by_key = {}
        neighbors = {image_id: [] for image_id in image_ids}
        for pair in self.pairs:
            if pair.image_id_a not in image_id_set or pair.image_id_b not in image_id_set:
                raise ValueError(f"Candidate pair {pair.key} refers to an unknown image")
            if pair.key in pair_by_key:
                raise ValueError(f"Duplicate candidate pair: {pair.key}")
            pair_by_key[pair.key] = pair
            neighbors[pair.image_id_a].append(pair.image_id_b)
            neighbors[pair.image_id_b].append(pair.image_id_a)

        pairs = tuple(pair_by_key[key] for key in sorted(pair_by_key))
        frozen_neighbors = {
            image_id: tuple(sorted(image_neighbors))
            for image_id, image_neighbors in neighbors.items()
        }
        object.__setattr__(self, "image_ids", image_ids)
        object.__setattr__(self, "pairs", pairs)
        object.__setattr__(self, "neighbors", MappingProxyType(frozen_neighbors))
        object.__setattr__(self, "pair_by_key", MappingProxyType(pair_by_key))

    def __len__(self) -> int:
        return len(self.pairs)


@dataclass(frozen=True)
class CandidatePairBatch:
    """One request to a sampler, including reproducibility diagnostics."""

    requested_count: int
    pairs: tuple[CandidatePair, ...]
    cycle_indices: tuple[int, ...]
    seed: int
    exhausted: bool
    sample_seconds: float

    def __post_init__(self) -> None:
        if len(self.pairs) != len(self.cycle_indices):
            raise ValueError("Each sampled pair must have one sampling-cycle index")

    def __len__(self) -> int:
        return len(self.pairs)


def _optical_axis_world(pose) -> np.ndarray:
    """Return the world-space direction of the camera's positive z-axis."""
    axis = np.asarray(pose.camera_to_world[:3, 2], dtype=np.float64)
    norm = np.linalg.norm(axis)
    if not np.isfinite(norm) or norm <= 0:
        raise ValueError("Camera optical axis is invalid")
    return axis / norm


def build_candidate_pair_graph(
    poses: PoseSet,
    *,
    neighbors_per_image: int = 10,
    max_optical_axis_angle_degrees: float = 45.0,
) -> CandidatePairGraph:
    """Build the unique, angle-filtered union of per-camera k-NN pairs."""
    build_start = time.perf_counter()
    if neighbors_per_image < 1:
        raise ValueError("neighbors_per_image must be positive")
    if not 0 < max_optical_axis_angle_degrees <= 180:
        raise ValueError("max_optical_axis_angle_degrees must be in (0, 180]")

    image_ids = tuple(sorted(poses.by_image_id))
    if len(image_ids) < 2:
        raise ValueError("At least two camera poses are required to form image pairs")

    effective_neighbor_count = min(neighbors_per_image, len(image_ids) - 1)
    centers = np.stack([poses[image_id].camera_center for image_id in image_ids])
    if not np.isfinite(centers).all():
        raise ValueError("Camera centers contain non-finite values")

    center_offsets = centers[:, None, :] - centers[None, :, :]
    pairwise_squared_distances = np.sum(center_offsets * center_offsets, axis=2)
    # Exclude each camera itself without imposing any threshold on distances
    # between different cameras (including a possible zero distance).
    np.fill_diagonal(pairwise_squared_distances, np.inf)
    neighbor_indices = np.argsort(
        pairwise_squared_distances,
        axis=1,
        kind="stable",
    )[:, :effective_neighbor_count]

    unfiltered_pair_keys: set[PairKey] = set()
    for camera_index, row in enumerate(neighbor_indices):
        for neighbor_index in row:
            neighbor_index = int(neighbor_index)
            unfiltered_pair_keys.add(
                _pair_key(image_ids[camera_index], image_ids[neighbor_index])
            )

    axes = {
        image_id: _optical_axis_world(poses[image_id])
        for image_id in image_ids
    }
    pairs = []
    rejected_count = 0
    for image_id_a, image_id_b in sorted(unfiltered_pair_keys):
        cosine = float(np.clip(np.dot(axes[image_id_a], axes[image_id_b]), -1.0, 1.0))
        angle_degrees = float(np.degrees(np.arccos(cosine)))
        if angle_degrees >= max_optical_axis_angle_degrees:
            rejected_count += 1
            continue
        distance = float(
            np.linalg.norm(poses[image_id_a].camera_center - poses[image_id_b].camera_center)
        )
        pairs.append(
            CandidatePair(
                image_id_a=image_id_a,
                image_id_b=image_id_b,
                camera_center_distance=distance,
                optical_axis_angle_degrees=angle_degrees,
            )
        )

    return CandidatePairGraph(
        image_ids=image_ids,
        pairs=tuple(pairs),
        neighbors_per_image=effective_neighbor_count,
        max_optical_axis_angle_degrees=max_optical_axis_angle_degrees,
        neighbor_pair_count=len(unfiltered_pair_keys),
        angle_rejected_pair_count=rejected_count,
        build_seconds=time.perf_counter() - build_start,
    )


class CandidatePairSampler:
    """Sample graph pairs uniformly by camera without pair replacement.

    Image availability is reset only when the current sampling cycle can no
    longer produce a pair. Used pair edges are retained across cycles and
    across calls to :meth:`sample`.
    """

    def __init__(self, graph: CandidatePairGraph, seed: int = 0):
        self.graph = graph
        self.seed = seed
        self._random = np.random.default_rng(seed)
        self._used_pair_keys: set[PairKey] = set()
        self._available_image_ids = set(graph.image_ids)
        self._cycle_index = 1

    @property
    def used_pair_count(self) -> int:
        return len(self._used_pair_keys)

    @property
    def cycle_index(self) -> int:
        return self._cycle_index

    @property
    def exhausted(self) -> bool:
        return self.used_pair_count == len(self.graph)

    def _available_neighbors(self, image_id: int) -> list[int]:
        return [
            neighbor_id
            for neighbor_id in self.graph.neighbors[image_id]
            if neighbor_id in self._available_image_ids
            and _pair_key(image_id, neighbor_id) not in self._used_pair_keys
        ]

    def _available_anchors(self) -> list[int]:
        return [
            image_id
            for image_id in sorted(self._available_image_ids)
            if self._available_neighbors(image_id)
        ]

    def sample(self, count: int) -> CandidatePairBatch:
        """Return up to ``count`` new pairs, continuing the current cycle."""
        sample_start = time.perf_counter()
        if count < 0:
            raise ValueError("Candidate pair count cannot be negative")

        sampled_pairs = []
        cycle_indices = []
        while len(sampled_pairs) < count and not self.exhausted:
            anchors = self._available_anchors()
            if not anchors:
                self._available_image_ids = set(self.graph.image_ids)
                self._cycle_index += 1
                anchors = self._available_anchors()
                if not anchors:
                    break

            anchor = anchors[int(self._random.integers(len(anchors)))]
            neighbors = self._available_neighbors(anchor)
            neighbor = neighbors[int(self._random.integers(len(neighbors)))]
            key = _pair_key(anchor, neighbor)

            sampled_pairs.append(self.graph.pair_by_key[key])
            cycle_indices.append(self._cycle_index)
            self._used_pair_keys.add(key)
            self._available_image_ids.remove(anchor)
            self._available_image_ids.remove(neighbor)

        return CandidatePairBatch(
            requested_count=count,
            pairs=tuple(sampled_pairs),
            cycle_indices=tuple(cycle_indices),
            seed=self.seed,
            exhausted=self.exhausted,
            sample_seconds=time.perf_counter() - sample_start,
        )
