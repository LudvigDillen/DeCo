#!/usr/bin/env python3
"""Align and visualize monocular depth maps using calibrated camera poses.

Mip-NeRF 360 poses are aligned to monocular metric depth through feature
triangulation. ETH3D poses are already metric and use their supplied scale.

Example::

    python -m depth_refinement.cli stump
"""

from __future__ import annotations

import argparse
import logging
import math
from pathlib import Path

import numpy as np

# Re-export these types so existing imports from this entry point keep working
# while the implementation remains split into focused modules.
from depth_refinement.data import (
    MODEL_SPECS,
    load_eth3d_scene,
    load_mip360_scene,
    select_training_split,
)
from depth_refinement.scale.pairs import (
    CandidatePairSampler,
    build_candidate_pair_graph,
)
from depth_refinement.scale.depth_filter import (
    resolve_torch_device,
    sample_and_filter_pair_depths,
)
from depth_refinement.scale.features import SiftFeatureMatcher
from depth_refinement.scale.geometry import triangulate_and_filter_pair
from depth_refinement.scale.estimate import aggregate_scene_scale, estimate_pair_scale
from depth_refinement.scale.summary import (
    summarize_candidate_pairs as _summarize_candidate_pairs,
    summarize_depth_filtering as _summarize_depth_filtering,
    summarize_feature_matches as _summarize_feature_matches,
    summarize_scene as _summarize,
    summarize_pair_scales as _summarize_pair_scales,
    summarize_triangulation as _summarize_triangulation,
    summarize_scene_scale as _summarize_scene_scale,
)


_LOGGER = logging.getLogger(__name__)


def _parse_bool(value: str) -> bool:
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"Expected true or false, got {value!r}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("scene", nargs="?", default="stump", help="Scene name")
    parser.add_argument("--dataset", choices=("mip360", "eth3d"), default="mip360")
    parser.add_argument(
        "--split-json", type=Path,
        help="Mip-NeRF 360 train/test split; align depths using training images only",
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        help=(
            "Dataset root. Defaults to datasets/mip360 for Mip-NeRF 360 and "
            "datasets/eth3d-eval for ETH3D"
        ),
    )
    parser.add_argument("--image-folder", default="images_4", help="Mip-NeRF 360 only")
    parser.add_argument(
        "--colmap-subdir", type=Path, default=Path("sparse/0"), help="Mip-NeRF 360 only"
    )
    parser.add_argument("--model", choices=tuple(MODEL_SPECS), default="moge3-vitl")
    parser.add_argument(
        "--checkpoint", type=Path, help="Override the selected model's checkpoint"
    )
    parser.add_argument("--cache-dir", type=Path, help="Override the selected model's scene cache")
    parser.add_argument("--downsample", type=int, help="COLMAP-to-RGB resolution factor")
    parser.add_argument("--resolution-level", type=int, choices=range(10), default=9)
    parser.add_argument(
        "--refine-steps", type=int, default=3, help="MoGe-3 sparse refinement steps"
    )
    parser.add_argument("--no-fp16", dest="use_fp16", action="store_false")
    parser.add_argument(
        "--no-build-depths",
        dest="build_if_missing",
        action="store_false",
        help="Fail instead of generating missing depth/mask pairs",
    )
    parser.add_argument("--overwrite-depths", action="store_true")
    parser.add_argument(
        "--preload",
        action="store_true",
        help="Keep every decoded float32 depth and mask in RAM",
    )
    parser.add_argument(
        "--no-viewer",
        action="store_true",
        help="Skip Rerun visualization. Enabled ETH3D evaluation still runs.",
    )
    parser.add_argument(
        "--unscaled-poses",
        action="store_true",
        help=(
            "Visualize the original COLMAP pose set without estimating its metric scale; "
            "this skips pair selection, SIFT matching, triangulation, and scale estimation"
        ),
    )
    parser.add_argument(
        "--optimize-depth",
        type=_parse_bool,
        default=True,
        help="Optimize depth maps before visualization",
    )
    parser.add_argument(
        "--depth-parameterization",
        choices=(
            "dense-affine", "point-mlp", "baseline-z-mlp",
            "baseline-scale", "baseline-affine", "baseline-inverse-affine", "vggt-features",
        ),
        default="point-mlp",
        help="Depth-correction representation used during optimization",
    )
    parser.add_argument(
        "--depth-feature-rank", type=int, default=256,
        help="vggt-features: whitened VGGT-Omega feature directions kept per image "
             "(0: only a per-image scale)",
    )
    parser.add_argument(
        "--depth-feature-eigenvalue-floor", type=float, default=1e-6,
        help="vggt-features: drop feature directions with less relative variance than this",
    )
    parser.add_argument(
        "--depth-feature-variance-fraction", type=float, default=1.0,
        help="vggt-features: per image, keep only the leading directions explaining this "
             "fraction of the feature variance (e.g. 0.95); 1 keeps all",
    )
    parser.add_argument(
        "--depth-optimizer", choices=("adam", "lm"), default="adam",
        help="lm: Levenberg-Marquardt on truncated squared log-depth residuals "
             "(vggt-features only; needs --depth-normal-weight 0; ignores --depth-loss)",
    )
    parser.add_argument("--depth-lm-iterations", type=int, default=30)
    parser.add_argument("--depth-lm-max-pairs", type=int, default=512,
                        help="LM: directed pairs per selection, a fixed random subset")
    parser.add_argument("--depth-lm-pair-update-interval", type=int, default=10)
    parser.add_argument("--depth-lm-initial-damping", type=float, default=1e-3,
                        help="LM: initial damping relative to the largest Hessian diagonal entry")
    parser.add_argument("--depth-optimization-iterations", type=int, default=500)
    parser.add_argument("--depth-optimization-learning-rate", type=float, default=1e-2)
    parser.add_argument("--depth-identity-weight", type=float, default=0.0)
    parser.add_argument("--depth-normal-weight", type=float, default=10.0)
    parser.add_argument(
        "--depth-normal-source", choices=("depth", "moge"), default="depth",
        help="Reference normals: original depth gradients or cached MoGe predictions",
    )
    parser.add_argument(
        "--depth-normal-max-relative-jump", type=float, default=0.0,
        help="Maximum neighbor/center relative depth difference for normal supervision; "
             "measured on original optimization-grid depths (0 disables filtering)",
    )
    parser.add_argument("--depth-loss", choices=("mse", "l1", "huber"), default="l1")
    parser.add_argument("--depth-huber-delta", type=float, default=0.05)
    parser.add_argument("--depth-optimization-max-resolution", type=int, default=128)
    parser.add_argument("--depth-pair-evaluation-max-resolution", type=int, default=128)
    parser.add_argument("--depth-pair-update-interval", type=int, default=100)
    parser.add_argument("--depth-pair-minimum-valid-fraction", type=float, default=0.15)
    parser.add_argument("--depth-residual-threshold", type=float, default=0.20)
    parser.add_argument(
        "--depth-graduated-nonconvexity",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Linearly decrease the pair-selection and loss residual cutoff over the first half of optimization",
    )
    parser.add_argument(
        "--depth-graduated-threshold-start", type=float, default=0.20,
        help="Initial pair-selection and loss cutoff when scheduling",
    )
    parser.add_argument(
        "--depth-graduated-threshold-end", type=float, default=0.02,
        help="Pair-selection and loss cutoff reached halfway through optimization",
    )
    parser.add_argument("--depth-pair-batch-size", type=int, default=8192)  # TODO: perhaps unneccessary to have sep with below
    parser.add_argument("--depth-pairs-per-iteration", type=int, default=8192)
    parser.add_argument("--depth-optimization-log-interval", type=int, default=25)
    parser.add_argument("--depth-snapshot-interval", type=int, default=100)
    parser.add_argument("--depth-history-point-stride", type=int, default=2)
    parser.add_argument("--depth-optimization-seed", type=int, default=0)
    parser.add_argument("--point-stride", type=int, default=8)
    parser.add_argument(
        "--compute-entropy",
        action="store_true",
        help="Compute the optional global point-cloud entropy diagnostic",
    )
    parser.add_argument(
        "--max-depth", type=float, default=float("inf"),
        help="Drop lifted points beyond this depth in evaluation and visualization",
    )
    parser.add_argument("--frustum-scale", type=float, default=0.5)
    parser.add_argument("--max-frames", type=int)
    parser.add_argument(
        "--save", type=Path, help="Write a .rrd recording instead of opening Rerun"
    )
    parser.add_argument(
        "--per-image-depth-scale",
        type=_parse_bool,
        default=False,
        help="ETH3D: rescale every depth map to the metric poses via SIFT triangulation; "
             "always applied to scale-free models such as vggt-omega",
    )
    parser.add_argument(
        "--evaluate-eth3d",
        type=_parse_bool,
        default=True,
        help="Evaluate lifted ETH3D clouds before and after depth optimization",
    )
    parser.add_argument(
        "--eth3d-evaluator",
        type=Path,
        help=(
            "Official ETH3DMultiViewEvaluation executable; otherwise use "
            "$ETH3D_EVALUATOR, PATH, or the repository tools build"
        ),
    )
    parser.add_argument(
        "--eth3d-evaluation-output-dir",
        type=Path,
        help="Directory for ETH3D point clouds, logs, JSON, and comparison CSV",
    )
    parser.add_argument(
        "--eth3d-pose-dir",
        type=Path,
        help=(
            "Use a different poses folder for refinement and evaluation "
            "(one camera-from-world .npy per image)"
        ),
    )
    parser.add_argument(
        "--eth3d-evaluation-tolerances",
        default="0.01,0.02,0.05,0.1,0.2,0.5",
        help="Comma-separated ETH3D distance tolerances in metres",
    )
    parser.add_argument(
        "--eth3d-evaluation-point-stride",
        type=int,
        default=1,
        help="Pixel stride used only when exporting clouds for ETH3D evaluation",
    )
    parser.add_argument(
        "--eth3d-laser-scan-max-points",
        type=int,
        default=500_000,
        help="Maximum aligned laser-scan points stored in the Rerun recording",
    )
    parser.add_argument(
        "--candidate-pairs",
        type=int,
        default=30,
        help="Target number of pairs valid after geometry and depth filtering",
    )
    parser.add_argument(
        "--pair-neighbors",
        type=int,
        default=10,
        help="Nearest camera centers considered per image",
    )
    parser.add_argument(
        "--max-optical-axis-angle",
        type=float,
        default=45.0,
        help="Reject pairs at or above this optical-axis angle in degrees",
    )
    parser.add_argument("--pair-seed", type=int, default=0, help="Candidate-pair sampling seed")
    parser.add_argument(
        "--sift-max-features",
        type=int,
        default=4096,
        help="Maximum number of SIFT features retained per image",
    )
    parser.add_argument(
        "--sift-ratio",
        type=float,
        default=0.8,
        help="Bidirectional nearest-neighbor ratio-test threshold",
    )
    parser.add_argument(
        "--minimum-mutual-matches",
        type=int,
        default=20,
        help="Minimum SIFT matches required before sending a pair to triangulation",
    )
    parser.add_argument(
        "--max-reprojection-error",
        type=float,
        default=2.0,
        help="Maximum reprojection error in each image, in working-resolution pixels",
    )
    parser.add_argument(
        "--min-triangulation-angle",
        type=float,
        default=5.0,
        help="Minimum angle between matched observation rays, in degrees",
    )
    parser.add_argument(
        "--trusted-depth-min",
        type=float,
        default=0.2,
        help="Minimum monocular depth used for scale observations, in metres",
    )
    parser.add_argument(
        "--trusted-depth-max",
        type=float,
        default=15.0,
        help="Maximum monocular depth used for scale observations, in metres",
    )
    parser.add_argument(
        "--minimum-valid-matches",
        type=int,
        default=20,
        help="Matches a pair must retain after geometry and depth filtering",
    )
    parser.add_argument(
        "--depth-sampling-device",
        default="auto",
        help="Torch device for bilinear depth sampling, e.g. auto, cpu, or cuda:0",
    )
    parser.add_argument(
        "--max-validation-rounds",
        type=int,
        default=5,
        help="Maximum number of match/geometry/depth validation rounds",
    )
    return parser.parse_args(argv)


def depth_optimizer_config(options: argparse.Namespace):
    """The :class:`DepthOptimizerConfig` described by parsed command-line ``options``."""
    from depth_refinement.optimization.optimizer import DepthOptimizerConfig

    return DepthOptimizerConfig(
        iterations=options.depth_optimization_iterations,
        learning_rate=options.depth_optimization_learning_rate,
        identity_weight=options.depth_identity_weight,
        normal_weight=options.depth_normal_weight,
        normal_source=options.depth_normal_source,
        normal_max_relative_jump=options.depth_normal_max_relative_jump,
        residual_threshold=options.depth_residual_threshold,
        graduated_nonconvexity=options.depth_graduated_nonconvexity,
        graduated_threshold_start=options.depth_graduated_threshold_start,
        graduated_threshold_end=options.depth_graduated_threshold_end,
        minimum_valid_fraction=options.depth_pair_minimum_valid_fraction,
        pair_update_interval=options.depth_pair_update_interval,
        pair_batch_size=options.depth_pair_batch_size,
        pairs_per_iteration=options.depth_pairs_per_iteration,
        log_interval=options.depth_optimization_log_interval,
        random_seed=options.depth_optimization_seed,
        parameterization=options.depth_parameterization,
        loss=options.depth_loss,
        huber_delta=options.depth_huber_delta,
        snapshot_interval=options.depth_snapshot_interval,
        feature_rank=options.depth_feature_rank,
        feature_eigenvalue_floor=options.depth_feature_eigenvalue_floor,
        feature_variance_fraction=options.depth_feature_variance_fraction,
        optimizer=options.depth_optimizer,
        lm_iterations=options.depth_lm_iterations,
        lm_pair_update_interval=options.depth_lm_pair_update_interval,
        lm_max_pairs=options.depth_lm_max_pairs,
        lm_initial_damping=options.depth_lm_initial_damping,
    )


def _optimize_depths(scene, poses, options, device):
    if not options.optimize_depth:
        _LOGGER.info(
            "Depth optimization disabled; visualizing the original depth maps."
        )
        return None

    from depth_refinement.optimization.optimizer import optimize_scene_depths

    config = depth_optimizer_config(options)
    return optimize_scene_depths(
        scene,
        poses,
        device=device,
        optimization_max_resolution=options.depth_optimization_max_resolution,
        pair_evaluation_max_resolution=options.depth_pair_evaluation_max_resolution,
        keep_depths_loaded=options.preload,
        config=config,
    )


def _validate_scale_pairs(
    scene, options, depth_sampling_device, trusted_depth_range, candidate_pairs
):
    """Collect SIFT pairs whose triangulated and monocular depths agree."""
    candidate_graph = build_candidate_pair_graph(
        scene.original_poses,
        neighbors_per_image=options.pair_neighbors,
        max_optical_axis_angle_degrees=options.max_optical_axis_angle,
    )
    candidate_sampler = CandidatePairSampler(candidate_graph, seed=options.pair_seed)
    feature_matcher = SiftFeatureMatcher(
        scene.frames,
        max_features=options.sift_max_features,
        ratio_threshold=options.sift_ratio,
    )
    if candidate_pairs < 1:
        raise ValueError("candidate_pairs must be positive")
    if options.minimum_mutual_matches < 1:
        raise ValueError("minimum_mutual_matches must be positive")
    if options.minimum_valid_matches < 1:
        raise ValueError("minimum_valid_matches must be positive")
    if options.max_validation_rounds < 1:
        raise ValueError("max_validation_rounds must be positive")

    valid_pairs = []
    total_proposed = 0
    requested_pairs = candidate_pairs
    stopping_reason = "maximum rounds reached"

    for round_index in range(1, options.max_validation_rounds + 1):
        _LOGGER.info(
            "Validation round %d/%d: requesting %d SIFT-supported pairs.",
            round_index,
            options.max_validation_rounds,
            requested_pairs,
        )

        # Cheaply replace weak SIFT pairs before running geometry and depth.
        supported_matches = []
        while len(supported_matches) < requested_pairs:
            missing_count = requested_pairs - len(supported_matches)
            candidate_batch = candidate_sampler.sample(missing_count)
            total_proposed += len(candidate_batch)
            if not candidate_batch.pairs:
                break
            _summarize_candidate_pairs(scene, candidate_graph, candidate_batch)
            feature_batch = feature_matcher.match_pairs(candidate_batch.pairs)
            _summarize_feature_matches(scene, feature_batch)
            supported_matches.extend(
                match
                for match in feature_batch.pair_matches
                if len(match) >= options.minimum_mutual_matches
            )

        _LOGGER.info(
            "%d/%d pairs have at least %d mutual SIFT matches and are ready for triangulation.%s",
            len(supported_matches),
            requested_pairs,
            options.minimum_mutual_matches,
            " Candidate graph exhausted." if candidate_sampler.exhausted else "",
        )
        if not supported_matches:
            stopping_reason = "no SIFT-supported candidates remain"
            break

        triangulated_pairs = [
            triangulate_and_filter_pair(
                match,
                scene.frames[match.pair.image_id_a],
                scene.frames[match.pair.image_id_b],
                max_reprojection_error=options.max_reprojection_error,
                min_triangulation_angle_degrees=options.min_triangulation_angle,
            )
            for match in supported_matches
        ]
        _summarize_triangulation(scene, triangulated_pairs)
        depth_filtered_pairs = [
            sample_and_filter_pair_depths(
                triangulated_pair,
                scene.frames[triangulated_pair.feature_matches.pair.image_id_a],
                scene.frames[triangulated_pair.feature_matches.pair.image_id_b],
                min_depth_m=trusted_depth_range[0],
                max_depth_m=trusted_depth_range[1],
                device=depth_sampling_device,
            )
            for triangulated_pair in triangulated_pairs
        ]
        _summarize_depth_filtering(
            scene,
            depth_filtered_pairs,
            options.minimum_valid_matches,
        )
        valid_pairs.extend(
            pair
            for pair in depth_filtered_pairs
            if len(pair) >= options.minimum_valid_matches
        )
        if not options.preload:
            scene.unload_depths()

        if len(valid_pairs) >= candidate_pairs:
            stopping_reason = "target reached"
            break
        if candidate_sampler.exhausted:
            stopping_reason = "candidate graph exhausted"
            break

        missing_count = candidate_pairs - len(valid_pairs)
        requested_pairs = (
            math.ceil(5 + total_proposed / len(valid_pairs) * missing_count)
            if valid_pairs
            else candidate_pairs + 5
        )

    _LOGGER.info(
        "Pair validation stopped after %d round(s): %d valid pairs from %d proposals; %s.",
        round_index,
        len(valid_pairs),
        total_proposed,
        stopping_reason,
    )
    return valid_pairs


def _make_depths_metric(scene, options, depth_sampling_device) -> None:
    """Scale each depth map to metres using the metric poses.

    With metric poses, SIFT triangulation is metric, so each image's
    monocular/triangulated depth ratio is that image's own scale.
    """
    candidate_pairs = max(options.candidate_pairs, 4 * len(scene.frames))
    _LOGGER.info(
        "Estimating one metric scale per %s depth map from %d SIFT pairs.",
        scene.model_name, candidate_pairs,
    )
    # Scale-free depth units have no metric meaning, so accept every cached
    # depth instead of the trusted metric interval.
    trusted_depth_range = (
        (options.trusted_depth_min, options.trusted_depth_max)
        if scene.metric_depth else (0.0, 65.535)
    )
    valid_pairs = _validate_scale_pairs(
        scene, options, depth_sampling_device, trusted_depth_range, candidate_pairs
    )
    if not valid_pairs:
        raise RuntimeError("Cannot make depths metric: no valid SIFT pairs")
    scale_estimate = aggregate_scene_scale(
        [estimate_pair_scale(pair) for pair in valid_pairs]
    )
    _summarize_scene_scale(scene, scale_estimate)
    observed = {
        image_id: distribution.median
        for image_id, distribution in scale_estimate.per_image.items()
    }
    fallback = float(np.median(list(observed.values())))
    unobserved = sorted(scene.frames[image_id].name for image_id in set(scene.frames) - set(observed))
    if unobserved:
        _LOGGER.warning(
            "%d/%d images have no scale observations and use the median image scale %.6g: %s",
            len(unobserved), len(scene.frames), fallback, ", ".join(unobserved),
        )
    scene.apply_depth_scales(
        {image_id: 1 / observed.get(image_id, fallback) for image_id in scene.frames}
    )


def _eth3d_evaluation_output_dir(options: argparse.Namespace) -> Path:
    if options.eth3d_evaluation_output_dir is not None:
        return options.eth3d_evaluation_output_dir
    if options.save is not None:
        return options.save.parent / f"{options.save.stem}_eth3d_metrics"
    return Path("out") / "eth3d_metrics" / f"{options.scene}_{options.model}"


def main() -> None:
    options = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    if options.depth_parameterization == "vggt-features" and options.model != "vggt-omega":
        raise ValueError("--depth-parameterization vggt-features needs --model vggt-omega")
    if options.eth3d_pose_dir is not None and options.dataset != "eth3d":
        raise ValueError("--eth3d-pose-dir requires --dataset eth3d")
    common_load_options = dict(
        scene=options.scene,
        model_name=options.model,
        checkpoint=options.checkpoint,
        cache_dir=options.cache_dir,
        resolution_level=options.resolution_level,
        refine_steps=options.refine_steps,
        use_fp16=options.use_fp16,
        build_if_missing=options.build_if_missing,
        overwrite_depths=options.overwrite_depths,
        preload=options.preload,
    )
    if options.dataset_root is not None:
        common_load_options["dataset_root"] = options.dataset_root
    if options.dataset == "eth3d":
        if options.downsample is not None:
            _LOGGER.warning("--downsample is ignored for ETH3D")
        scene = load_eth3d_scene(**common_load_options, pose_dir=options.eth3d_pose_dir)
    else:
        scene = load_mip360_scene(
            **common_load_options,
            image_folder=options.image_folder,
            colmap_subdir=options.colmap_subdir,
            downsample=options.downsample,
        )
    if options.split_json is not None:
        scene = select_training_split(scene, options.split_json)
    _summarize(scene, keep_loaded=options.preload)
    if not scene.metric_depth and options.dataset != "eth3d":
        raise ValueError(
            f"--model {options.model} predicts scale-free depth, which needs the metric ETH3D poses"
        )
    if options.dataset == "eth3d" or options.unscaled_poses:
        if options.dataset == "eth3d" and (
            options.per_image_depth_scale or not scene.metric_depth
        ):
            _make_depths_metric(
                scene, options, resolve_torch_device(options.depth_sampling_device)
            )
        elif options.dataset == "eth3d":
            _LOGGER.info(
                "Using the supplied metric ETH3D poses; skipping feature matching and scale estimation."
            )
        else:
            _LOGGER.info(
                "Using the original unscaled pose set; skipping feature matching and scale estimation."
            )
        if options.no_viewer and options.dataset != "eth3d":
            return

        depth_sampling_device = resolve_torch_device(options.depth_sampling_device)
        if options.compute_entropy:
            _LOGGER.info("Point-cloud entropy device: %s", depth_sampling_device)
        evaluator_path = None
        if options.dataset == "eth3d" and options.evaluate_eth3d:
            from depth_refinement.eth3d.evaluation import resolve_evaluator

            # Resolve this before the potentially long optimization so a missing
            # evaluator fails with an actionable message immediately.
            evaluator_path = resolve_evaluator(options.eth3d_evaluator)
        depth_refinement = _optimize_depths(
            scene, scene.original_poses, options, depth_sampling_device
        )
        if not options.no_viewer:
            from depth_refinement.visualization.rerun import visualize_raw_depths

            visualize_raw_depths(
                scene,
                poses=scene.original_poses,
                point_stride=options.point_stride,
                max_depth=options.max_depth,
                image_plane_distance=options.frustum_scale,
                max_frames=options.max_frames,
                save=options.save,
                keep_depths_loaded=options.preload,
                entropy_device=depth_sampling_device,
                compute_entropy=options.compute_entropy,
                depth_refinement=depth_refinement,
                laser_scan_project=(
                    scene.scene_dir / "dslr_scan_eval" / "scan_alignment.mlp"
                    if options.dataset == "eth3d"
                    else None
                ),
                laser_scan_max_points=options.eth3d_laser_scan_max_points,
                history_point_stride=options.depth_history_point_stride,
            )
        if options.dataset == "eth3d" and options.evaluate_eth3d:
            from depth_refinement.eth3d.evaluation import (
                evaluate_eth3d_refinement,
            )

            evaluate_eth3d_refinement(
                scene,
                scene.original_poses,
                depth_refinement=depth_refinement,
                evaluator_path=evaluator_path,
                output_dir=_eth3d_evaluation_output_dir(options),
                tolerances=options.eth3d_evaluation_tolerances,
                point_stride=options.eth3d_evaluation_point_stride,
                max_depth=options.max_depth,
                refinement_device=depth_sampling_device,
                keep_depths_loaded=options.preload,
            )
        return

    depth_sampling_device = resolve_torch_device(options.depth_sampling_device)
    _LOGGER.info("Monocular-depth sampling device: %s", depth_sampling_device)
    valid_pairs = _validate_scale_pairs(
        scene, options, depth_sampling_device,
        (options.trusted_depth_min, options.trusted_depth_max),
        options.candidate_pairs,
    )
    pair_scale_estimates = [estimate_pair_scale(pair) for pair in valid_pairs]
    _summarize_pair_scales(scene, pair_scale_estimates)
    scaled_poses = None
    if pair_scale_estimates:
        scene_scale_estimate = aggregate_scene_scale(pair_scale_estimates)
        _summarize_scene_scale(scene, scene_scale_estimate)
        scaled_poses = scene.scaled_pose_set(scene_scale_estimate.scene_scale)
        _LOGGER.info(
            "Scaled %d camera translations by %.6g into pseudo-metric units.",
            len(scaled_poses),
            scaled_poses.scale_from_original,
        )
    else:
        _LOGGER.warning("Cannot estimate a scene scale because no valid pairs remain.")
    if options.no_viewer:
        return
    if scaled_poses is None:
        raise RuntimeError(
            "Cannot optimize depths without a scene-scale estimate"
        )
    depth_refinement = _optimize_depths(
        scene, scaled_poses, options, depth_sampling_device
    )
    from depth_refinement.visualization.rerun import visualize_raw_depths

    visualize_raw_depths(
        scene,
        poses=scaled_poses,
        point_stride=options.point_stride,
        max_depth=options.max_depth,
        image_plane_distance=options.frustum_scale,
        max_frames=options.max_frames,
        save=options.save,
        keep_depths_loaded=options.preload,
        entropy_device=depth_sampling_device,
        compute_entropy=options.compute_entropy,
        depth_refinement=depth_refinement,
    )


if __name__ == "__main__":
    main()
