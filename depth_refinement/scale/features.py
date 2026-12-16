"""SIFT extraction and mutual ratio-test matching for candidate image pairs."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
from PIL import Image

from depth_refinement.data import DepthFrame
from depth_refinement.scale.pairs import CandidatePair

_LOGGER = logging.getLogger(__name__)


def _load_cv2():
    try:
        import cv2
    except ImportError as error:
        raise RuntimeError(
            "SIFT matching requires an OpenCV build with SIFT enabled."
        ) from error
    if not hasattr(cv2, "SIFT_create"):
        raise RuntimeError("This OpenCV build does not provide SIFT_create")
    return cv2


def _readonly_array(value, dtype, shape_tail: tuple[int, ...], name: str) -> np.ndarray:
    array = np.array(value, dtype=dtype, copy=True)
    if array.ndim != 1 + len(shape_tail) or array.shape[1:] != shape_tail:
        raise ValueError(f"{name} must have shape (N, {', '.join(map(str, shape_tail))})")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} contains non-finite values")
    array.setflags(write=False)
    return array


def _readonly_vector(value, dtype, name: str) -> np.ndarray:
    array = np.array(value, dtype=dtype, copy=True)
    if array.ndim != 1:
        raise ValueError(f"{name} must have shape (N,)")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} contains non-finite values")
    array.setflags(write=False)
    return array


@dataclass(frozen=True)
class SiftFeatures:
    """Immutable SIFT locations and descriptors for one image."""

    image_id: int
    points_xy: np.ndarray
    descriptors: np.ndarray
    extraction_seconds: float

    def __post_init__(self) -> None:
        points_xy = _readonly_array(self.points_xy, np.float32, (2,), "points_xy")
        descriptors = _readonly_array(
            self.descriptors, np.float32, (128,), "descriptors"
        )
        if len(points_xy) != len(descriptors):
            raise ValueError("SIFT point and descriptor counts differ")
        if not np.isfinite(self.extraction_seconds) or self.extraction_seconds < 0:
            raise ValueError("extraction_seconds must be finite and non-negative")
        object.__setattr__(self, "points_xy", points_xy)
        object.__setattr__(self, "descriptors", descriptors)

    def __len__(self) -> int:
        return len(self.points_xy)


@dataclass(frozen=True)
class PairMatchCounts:
    """Counts before and after each step-3 matching filter."""

    features_a: int
    features_b: int
    forward_two_neighbor: int
    reverse_two_neighbor: int
    forward_ratio: int
    reverse_ratio: int
    mutual: int


@dataclass(frozen=True)
class PairFeatureMatches:
    """Mutual SIFT correspondences for one candidate pair."""

    pair: CandidatePair
    feature_indices_a: np.ndarray
    feature_indices_b: np.ndarray
    points_a_xy: np.ndarray
    points_b_xy: np.ndarray
    descriptor_distances: np.ndarray
    counts: PairMatchCounts
    matching_seconds: float

    def __post_init__(self) -> None:
        indices_a = _readonly_vector(self.feature_indices_a, np.int32, "feature_indices_a")
        indices_b = _readonly_vector(self.feature_indices_b, np.int32, "feature_indices_b")
        points_a = _readonly_array(self.points_a_xy, np.float32, (2,), "points_a_xy")
        points_b = _readonly_array(self.points_b_xy, np.float32, (2,), "points_b_xy")
        distances = _readonly_vector(
            self.descriptor_distances, np.float32, "descriptor_distances"
        )
        if np.any(distances < 0):
            raise ValueError("descriptor_distances must be non-negative")
        match_count = len(indices_a)
        if not all(
            len(values) == match_count
            for values in (indices_b, points_a, points_b, distances)
        ):
            raise ValueError("Matched feature arrays have different lengths")
        if self.counts.mutual != match_count:
            raise ValueError("Mutual-match count does not match stored correspondences")
        if not np.isfinite(self.matching_seconds) or self.matching_seconds < 0:
            raise ValueError("matching_seconds must be finite and non-negative")
        object.__setattr__(self, "feature_indices_a", indices_a)
        object.__setattr__(self, "feature_indices_b", indices_b)
        object.__setattr__(self, "points_a_xy", points_a)
        object.__setattr__(self, "points_b_xy", points_b)
        object.__setattr__(self, "descriptor_distances", distances)

    def __len__(self) -> int:
        return self.counts.mutual


@dataclass(frozen=True)
class FeatureMatchingBatch:
    """Results and timings for one group of candidate pairs."""

    pair_matches: tuple[PairFeatureMatches, ...]
    newly_extracted_image_ids: tuple[int, ...]
    newly_extracted_feature_count: int
    extraction_seconds: float
    matching_seconds: float
    total_seconds: float

    def __len__(self) -> int:
        return len(self.pair_matches)


def _extract_sift(image_id: int, rgb_path: Path, max_features: int) -> SiftFeatures:
    cv2 = _load_cv2()
    extraction_start = time.perf_counter()
    with Image.open(rgb_path) as image:
        gray = np.asarray(image.convert("L"), dtype=np.uint8)
    sift = cv2.SIFT_create(nfeatures=max_features)
    keypoints, descriptors = sift.detectAndCompute(gray, None)
    if descriptors is None:
        points_xy = np.empty((0, 2), dtype=np.float32)
        descriptors = np.empty((0, 128), dtype=np.float32)
    else:
        # OpenCV can return a few extra equally ranked orientations around its
        # nfeatures boundary. Enforce the requested storage/matching limit.
        keypoints = keypoints[:max_features]
        descriptors = descriptors[:max_features]
        points_xy = np.asarray([keypoint.pt for keypoint in keypoints], dtype=np.float32)
    return SiftFeatures(
        image_id=image_id,
        points_xy=points_xy,
        descriptors=descriptors,
        extraction_seconds=time.perf_counter() - extraction_start,
    )


def _ratio_matches(
    raw_matches, ratio_threshold: float
) -> tuple[dict[int, tuple[int, float]], int, int]:
    accepted = {}
    two_neighbor_count = 0
    malformed_count = 0
    dmatch_type = _load_cv2().DMatch
    for neighbors in raw_matches:
        if not isinstance(neighbors, (tuple, list)):
            malformed_count += 1
            continue
        if len(neighbors) < 2:
            continue
        if len(neighbors) != 2 or not all(
            isinstance(match, dmatch_type) for match in neighbors
        ):
            malformed_count += 1
            continue
        try:
            best, second = neighbors
            best_distance = float(best.distance)
            second_distance = float(second.distance)
            query_index = int(best.queryIdx)
            train_index = int(best.trainIdx)
        except (AttributeError, TypeError, ValueError):
            # Some OpenCV wrappers pass the type check but have unreadable fields.
            malformed_count += 1
            continue
        two_neighbor_count += 1
        if best_distance < ratio_threshold * second_distance:
            accepted[query_index] = (train_index, best_distance)
    return accepted, two_neighbor_count, malformed_count


def match_sift_features(
    pair: CandidatePair,
    features_a: SiftFeatures,
    features_b: SiftFeatures,
    *,
    ratio_threshold: float = 0.8,
) -> PairFeatureMatches:
    """Apply a ratio test in both directions and retain mutual matches."""
    if pair.image_id_a != features_a.image_id or pair.image_id_b != features_b.image_id:
        raise ValueError("Candidate-pair IDs do not match the supplied SIFT features")
    if not 0 < ratio_threshold < 1:
        raise ValueError("ratio_threshold must be in (0, 1)")

    cv2 = _load_cv2()
    matching_start = time.perf_counter()
    matcher = None
    if len(features_a) and len(features_b):
        matcher = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)
        forward_raw = matcher.knnMatch(features_a.descriptors, features_b.descriptors, k=2)
    else:
        forward_raw = []

    forward, forward_two_neighbor, forward_malformed = _ratio_matches(
        forward_raw, ratio_threshold
    )
    del forward_raw  # Retain only Python scalars before the next native matcher call.
    reverse_raw = (
        matcher.knnMatch(features_b.descriptors, features_a.descriptors, k=2)
        if matcher is not None else []
    )
    reverse, reverse_two_neighbor, reverse_malformed = _ratio_matches(
        reverse_raw, ratio_threshold
    )
    if forward_malformed or reverse_malformed:
        _LOGGER.warning(
            "Skipping malformed OpenCV kNN rows for images %d/%d: %d forward, %d reverse",
            pair.image_id_a,
            pair.image_id_b,
            forward_malformed,
            reverse_malformed,
        )
    mutual = []
    for feature_index_a, (feature_index_b, distance) in sorted(forward.items()):
        reverse_match = reverse.get(feature_index_b)
        if reverse_match is not None and reverse_match[0] == feature_index_a:
            mutual.append((feature_index_a, feature_index_b, distance))

    if mutual:
        indices_a = np.asarray([match[0] for match in mutual], dtype=np.int32)
        indices_b = np.asarray([match[1] for match in mutual], dtype=np.int32)
        distances = np.asarray([match[2] for match in mutual], dtype=np.float32)
        points_a = features_a.points_xy[indices_a]
        points_b = features_b.points_xy[indices_b]
    else:
        indices_a = np.empty(0, dtype=np.int32)
        indices_b = np.empty(0, dtype=np.int32)
        distances = np.empty(0, dtype=np.float32)
        points_a = np.empty((0, 2), dtype=np.float32)
        points_b = np.empty((0, 2), dtype=np.float32)

    counts = PairMatchCounts(
        features_a=len(features_a),
        features_b=len(features_b),
        forward_two_neighbor=forward_two_neighbor,
        reverse_two_neighbor=reverse_two_neighbor,
        forward_ratio=len(forward),
        reverse_ratio=len(reverse),
        mutual=len(mutual),
    )
    return PairFeatureMatches(
        pair=pair,
        feature_indices_a=indices_a,
        feature_indices_b=indices_b,
        points_a_xy=points_a,
        points_b_xy=points_b,
        descriptor_distances=distances,
        counts=counts,
        matching_seconds=time.perf_counter() - matching_start,
    )


class SiftFeatureMatcher:
    """Extract each image once and match any number of candidate-pair batches."""

    def __init__(
        self,
        frames: Mapping[int, DepthFrame],
        *,
        max_features: int = 4096,
        ratio_threshold: float = 0.8,
    ):
        if max_features < 1:
            raise ValueError("max_features must be positive")
        if not 0 < ratio_threshold < 1:
            raise ValueError("ratio_threshold must be in (0, 1)")
        self.frames = dict(frames)
        self.max_features = max_features
        self.ratio_threshold = ratio_threshold
        self._features_by_image_id: dict[int, SiftFeatures] = {}

    def features_for(self, image_id: int) -> SiftFeatures:
        if image_id not in self.frames:
            raise KeyError(f"Unknown image ID: {image_id}")
        if image_id not in self._features_by_image_id:
            frame = self.frames[image_id]
            self._features_by_image_id[image_id] = _extract_sift(
                image_id, frame.rgb_path, self.max_features
            )
        return self._features_by_image_id[image_id]

    def match_pairs(self, pairs: Sequence[CandidatePair]) -> FeatureMatchingBatch:
        """Match a batch while reusing all features extracted by earlier calls."""
        total_start = time.perf_counter()
        cached_before = set(self._features_by_image_id)
        results = []
        for pair in pairs:
            features_a = self.features_for(pair.image_id_a)
            features_b = self.features_for(pair.image_id_b)
            results.append(
                match_sift_features(
                    pair,
                    features_a,
                    features_b,
                    ratio_threshold=self.ratio_threshold,
                )
            )

        newly_extracted_ids = tuple(sorted(set(self._features_by_image_id) - cached_before))
        extraction_seconds = sum(
            self._features_by_image_id[image_id].extraction_seconds
            for image_id in newly_extracted_ids
        )
        matching_seconds = sum(result.matching_seconds for result in results)
        return FeatureMatchingBatch(
            pair_matches=tuple(results),
            newly_extracted_image_ids=newly_extracted_ids,
            newly_extracted_feature_count=sum(
                len(self._features_by_image_id[image_id])
                for image_id in newly_extracted_ids
            ),
            extraction_seconds=extraction_seconds,
            matching_seconds=matching_seconds,
            total_seconds=time.perf_counter() - total_start,
        )
