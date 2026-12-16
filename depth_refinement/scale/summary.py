"""Logging summaries for the multi-depth refinement pipeline."""

from __future__ import annotations

import logging

import numpy as np

from depth_refinement.data import DepthScene
from depth_refinement.scale.depth_filter import DepthFilteredPair
from depth_refinement.scale.features import FeatureMatchingBatch
from depth_refinement.scale.geometry import TriangulatedPair
from depth_refinement.scale.pairs import CandidatePairBatch, CandidatePairGraph
from depth_refinement.scale.estimate import PairScaleEstimate, SceneScaleEstimate


_LOGGER = logging.getLogger(__name__)


def summarize_scene(scene: DepthScene, keep_loaded: bool) -> None:
    valid_pixels = 0
    total_pixels = 0
    sampled_valid_depths = []
    samples_per_frame = max(1, 250_000 // max(len(scene.frames), 1))
    resolutions = set()

    for frame in scene:
        depth_m, valid = frame.load_depth()
        resolutions.add((frame.width, frame.height))
        valid_pixels += int(valid.sum())
        total_pixels += valid.size
        if valid.any():
            values = depth_m[valid]
            stride = max(1, int(np.ceil(values.size / samples_per_frame)))
            sampled_valid_depths.append(values[::stride][:samples_per_frame])
        if not keep_loaded:
            frame.unload_depth()

    if sampled_valid_depths:
        all_depths = np.concatenate(sampled_valid_depths)
        depth_quantiles = np.percentile(all_depths, [1, 50, 99])
        depth_summary = ", ".join(
            f"p{percentile}={value:.3f}m"
            for percentile, value in zip((1, 50, 99), depth_quantiles)
        )
    else:
        depth_summary = "no valid depth"

    dataset_label = {
        "eth3d": "ETH3D", "mip360": "Mip-NeRF 360"
    }.get(scene.dataset_name, scene.dataset_name)
    _LOGGER.info("Loaded %s scene: %s", dataset_label, scene.name)
    _LOGGER.info("  %-18s %d from %s", "GT poses:", len(scene.original_poses), scene.colmap_dir)
    _LOGGER.info("  RGB images:        %s", scene.image_dir)
    _LOGGER.info("  depth model:       %s", scene.model_name)
    _LOGGER.info("  depth convention:  %s", scene.depth_convention)
    _LOGGER.info("  depth cache:       %s", scene.cache_dir)
    _LOGGER.info("  resolutions:       %s", ", ".join(f"{w}x{h}" for w, h in sorted(resolutions)))
    _LOGGER.info("  valid depth:       %.1f%% (%s)", 100.0 * valid_pixels / max(total_pixels, 1), depth_summary)
    _LOGGER.info("  validated loading: %.3fs", scene.load_seconds)


def summarize_candidate_pairs(
    scene: DepthScene,
    graph: CandidatePairGraph,
    batch: CandidatePairBatch,
) -> None:
    _LOGGER.info(
        "Candidate graph: %d pairs from %d-nearest neighbors; %d/%d rejected by axis angle (%.3fs)",
        len(graph),
        graph.neighbors_per_image,
        graph.angle_rejected_pair_count,
        graph.neighbor_pair_count,
        graph.build_seconds,
    )
    cycle_count = len(set(batch.cycle_indices))
    _LOGGER.info(
        "Sampled %d/%d candidate pairs with seed %d across %d cycle(s) (%.3fs)%s",
        len(batch),
        batch.requested_count,
        batch.seed,
        cycle_count,
        batch.sample_seconds,
        "; graph exhausted" if batch.exhausted else "",
    )
    for pair_index, (pair, cycle_index) in enumerate(
        zip(batch.pairs, batch.cycle_indices), start=1
    ):
        _LOGGER.info(
            "  pair %02d: %s <-> %s, distance=%.4g pose units, axis=%.1fdeg, cycle=%d",
            pair_index,
            scene.frames[pair.image_id_a].name,
            scene.frames[pair.image_id_b].name,
            pair.camera_center_distance,
            pair.optical_axis_angle_degrees,
            cycle_index,
        )


def summarize_feature_matches(
    scene: DepthScene,
    batch: FeatureMatchingBatch,
) -> None:
    counts = [result.counts for result in batch.pair_matches]
    _LOGGER.info(
        "SIFT: extracted %d features from %d new images in %.3fs; matched %d pairs in %.3fs (%.3fs total)",
        batch.newly_extracted_feature_count,
        len(batch.newly_extracted_image_ids),
        batch.extraction_seconds,
        len(batch),
        batch.matching_seconds,
        batch.total_seconds,
    )
    _LOGGER.info(
        "SIFT match counts: two-neighbor=%d/%d, ratio=%d/%d, mutual=%d",
        sum(count.forward_two_neighbor for count in counts),
        sum(count.reverse_two_neighbor for count in counts),
        sum(count.forward_ratio for count in counts),
        sum(count.reverse_ratio for count in counts),
        sum(count.mutual for count in counts),
    )
    for pair_index, result in enumerate(batch.pair_matches, start=1):
        count = result.counts
        _LOGGER.info(
            "  match %02d: %s <-> %s, features=%d/%d, ratio=%d/%d, mutual=%d (%.3fs)",
            pair_index,
            scene.frames[result.pair.image_id_a].name,
            scene.frames[result.pair.image_id_b].name,
            count.features_a,
            count.features_b,
            count.forward_ratio,
            count.reverse_ratio,
            count.mutual,
            result.matching_seconds,
        )


def summarize_triangulation(
    scene: DepthScene,
    results: list[TriangulatedPair],
) -> None:
    totals = (
        np.sum(
            [
                [
                    result.counts.input_matches,
                    result.counts.finite_triangulations,
                    result.counts.positive_depth,
                    result.counts.reprojection,
                    result.counts.triangulation_angle,
                ]
                for result in results
            ],
            axis=0,
            dtype=np.int64,
        )
        if results
        else np.zeros(5, dtype=np.int64)
    )
    _LOGGER.info(
        "Geometry: input=%d, finite=%d, positive-depth=%d, reprojection=%d, angle=%d (%.3fs)",
        *totals,
        sum(result.processing_seconds for result in results),
    )
    angles = (
        np.concatenate([result.triangulation_angles_degrees for result in results])
        if results
        else np.empty(0)
    )
    angles = angles[np.isfinite(angles)]
    if len(angles):
        p10, p50, p90 = np.percentile(angles, [10, 50, 90])
        _LOGGER.info(
            "Triangulation angles: p10=%.2fdeg, p50=%.2fdeg, p90=%.2fdeg",
            p10,
            p50,
            p90,
        )
    for pair_index, result in enumerate(results, start=1):
        pair = result.feature_matches.pair
        count = result.counts
        _LOGGER.info(
            "  geometry %02d: %s <-> %s, %d -> %d -> %d -> %d -> %d (%.3fs)",
            pair_index,
            scene.frames[pair.image_id_a].name,
            scene.frames[pair.image_id_b].name,
            count.input_matches,
            count.finite_triangulations,
            count.positive_depth,
            count.reprojection,
            count.triangulation_angle,
            result.processing_seconds,
        )


def summarize_depth_filtering(
    scene: DepthScene,
    results: list[DepthFilteredPair],
    minimum_valid_matches: int,
) -> None:
    totals = (
        np.sum(
            [
                [
                    result.counts.geometric,
                    result.counts.in_bounds,
                    result.counts.valid_mask,
                    result.counts.finite_depth,
                    result.counts.depth_range,
                ]
                for result in results
            ],
            axis=0,
            dtype=np.int64,
        )
        if results
        else np.zeros(5, dtype=np.int64)
    )
    _LOGGER.info(
        "Monocular depth: geometry=%d, in-bounds=%d, valid-mask=%d, finite=%d, range=%d (%.3fs)",
        *totals,
        sum(result.processing_seconds for result in results),
    )
    retained_pairs = sum(len(result) >= minimum_valid_matches for result in results)
    _LOGGER.info(
        "%d/%d pairs retain at least %d matches after step 5 in this round.",
        retained_pairs,
        len(results),
        minimum_valid_matches,
    )
    for pair_index, result in enumerate(results, start=1):
        pair = result.triangulated_pair.feature_matches.pair
        count = result.counts
        _LOGGER.info(
            "  depth %02d: %s <-> %s, %d -> %d -> %d -> %d -> %d (%.3fs)",
            pair_index,
            scene.frames[pair.image_id_a].name,
            scene.frames[pair.image_id_b].name,
            count.geometric,
            count.in_bounds,
            count.valid_mask,
            count.finite_depth,
            count.depth_range,
            result.processing_seconds,
        )


def summarize_pair_scales(
    scene: DepthScene,
    results: list[PairScaleEstimate],
) -> None:
    match_count = sum(len(result) for result in results)
    _LOGGER.info(
        "Pair-scale observations: %d pairs, %d matches, %d observations (%.3fs)",
        len(results),
        match_count,
        2 * match_count,
        sum(result.processing_seconds for result in results),
    )
    for pair_index, result in enumerate(results, start=1):
        pair = result.depth_filtered_pair.triangulated_pair.feature_matches.pair
        observations = np.concatenate(
            (result.scale_observations_a, result.scale_observations_b)
        )
        q25, q75 = np.percentile(observations, [25, 75])
        _LOGGER.info(
            "  scale %02d: %s <-> %s, matches=%d, median=%.6g, IQR=[%.6g, %.6g], views=%.6g/%.6g, disagreement=%.2f%%",
            pair_index,
            scene.frames[pair.image_id_a].name,
            scene.frames[pair.image_id_b].name,
            len(result),
            result.pair_scale,
            q25,
            q75,
            np.median(result.scale_observations_a),
            np.median(result.scale_observations_b),
            100 * np.median(result.relative_disagreements),
        )


def summarize_scene_scale(
    scene: DepthScene,
    result: SceneScaleEstimate,
) -> None:
    distribution = result.pair_distribution
    if not scene.metric_depth:
        scale_unit = "depth-unit/metre"
    else:
        scale_unit = "metres/SfM-unit"
    _LOGGER.info(
        "Scene scale: %.6g %s from %d equally weighted pairs; IQR=[%.6g, %.6g], MAD=%.6g (%.3fs)",
        result.scene_scale,
        scale_unit,
        distribution.count,
        distribution.q25,
        distribution.q75,
        distribution.mad,
        result.processing_seconds,
    )
    for image_id, image_distribution in sorted(
        result.per_image.items(), key=lambda item: scene.frames[item[0]].name
    ):
        _LOGGER.info(
            "  image scale: %s, observations=%d, median=%.6g, IQR=[%.6g, %.6g], MAD=%.6g",
            scene.frames[image_id].name,
            image_distribution.count,
            image_distribution.median,
            image_distribution.q25,
            image_distribution.q75,
            image_distribution.mad,
        )
