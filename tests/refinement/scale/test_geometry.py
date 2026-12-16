import unittest
from pathlib import Path

import numpy as np

from depth_refinement.data import CameraPose, DepthFrame
from depth_refinement.scale.features import PairFeatureMatches, PairMatchCounts
from depth_refinement.scale.geometry import triangulate_and_filter_pair
from depth_refinement.scale.pairs import CandidatePair


def _frame(image_id, center, intrinsics):
    camera_to_world = np.eye(4)
    camera_to_world[:3, 3] = center
    pose = CameraPose(np.linalg.inv(camera_to_world), camera_to_world)
    return DepthFrame(
        image_id=image_id,
        camera_id=image_id,
        name=f"{image_id}.png",
        rgb_path=Path("unused.png"),
        depth_path=Path("unused_depth.png"),
        mask_path=Path("unused_mask.png"),
        intrinsics=intrinsics,
        pose=pose,
        width=640,
        height=480,
    )


def _project(points_world, frame):
    points_camera = (
        points_world @ frame.world_to_camera[:3, :3].T
        + frame.world_to_camera[:3, 3]
    )
    pixels_h = points_camera @ frame.intrinsics.T
    return pixels_h[:, :2] / pixels_h[:, 2:3]


def _feature_matches(points_a, points_b):
    count = len(points_a)
    pair = CandidatePair(1, 2, 1.0, 0.0)
    indices = np.arange(count, dtype=np.int32)
    return PairFeatureMatches(
        pair=pair,
        feature_indices_a=indices,
        feature_indices_b=indices,
        points_a_xy=points_a,
        points_b_xy=points_b,
        descriptor_distances=np.ones(count, dtype=np.float32),
        counts=PairMatchCounts(count, count, count, count, count, count, count),
        matching_seconds=0.0,
    )


class TriangulationTest(unittest.TestCase):
    def test_triangulates_and_applies_filters_in_order(self):
        intrinsics = np.array(
            [[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]]
        )
        frame_a = _frame(1, [0, 0, 0], intrinsics)
        frame_b = _frame(2, [1, 0, 0], intrinsics)
        points_world = np.array(
            [
                [0.0, 0.0, 5.0],       # valid
                [0.5, 0.2, 8.0],       # valid
                [0.0, 0.0, 100.0],     # triangulation angle below 5 degrees
                [0.0, 0.0, -5.0],      # behind both cameras
                [0.0, 0.0, 5.0],       # deliberately inconsistent observation
            ]
        )
        points_a = _project(points_world, frame_a)
        points_b = _project(points_world, frame_b)
        points_b[-1, 1] += 50.0

        result = triangulate_and_filter_pair(
            _feature_matches(points_a, points_b),
            frame_a,
            frame_b,
            max_reprojection_error=2.0,
            min_triangulation_angle_degrees=5.0,
        )

        self.assertEqual(result.counts.input_matches, 5)
        self.assertEqual(result.counts.finite_triangulations, 5)
        self.assertEqual(result.counts.positive_depth, 4)
        self.assertEqual(result.counts.reprojection, 3)
        self.assertEqual(result.counts.triangulation_angle, 2)
        np.testing.assert_array_equal(result.valid_mask, [True, True, False, False, False])
        np.testing.assert_allclose(result.points_world[:2], points_world[:2], atol=1e-8)
        self.assertLess(result.reprojection_errors_a[0], 1e-8)
        self.assertGreater(result.reprojection_errors_a[-1], 2.0)

    def test_rejects_invalid_thresholds(self):
        intrinsics = np.eye(3)
        frame_a = _frame(1, [0, 0, 0], intrinsics)
        frame_b = _frame(2, [1, 0, 0], intrinsics)
        matches = _feature_matches(np.empty((0, 2)), np.empty((0, 2)))
        with self.assertRaisesRegex(ValueError, "max_reprojection_error"):
            triangulate_and_filter_pair(matches, frame_a, frame_b, max_reprojection_error=0)
        with self.assertRaisesRegex(ValueError, "min_triangulation_angle"):
            triangulate_and_filter_pair(
                matches, frame_a, frame_b, min_triangulation_angle_degrees=181
            )


if __name__ == "__main__":
    unittest.main()
