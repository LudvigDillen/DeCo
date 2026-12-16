import unittest
from pathlib import Path

import numpy as np

from depth_refinement.data import CameraPose, DepthFrame
from depth_refinement.scale.depth_filter import _sample_bilinear, sample_and_filter_pair_depths
from depth_refinement.scale.features import PairFeatureMatches, PairMatchCounts
from depth_refinement.scale.geometry import GeometryFilterCounts, TriangulatedPair
from depth_refinement.scale.pairs import CandidatePair


def _frame(image_id, depth, valid):
    pose = CameraPose(np.eye(4), np.eye(4))
    frame = DepthFrame(
        image_id=image_id,
        camera_id=image_id,
        name=f"{image_id}.png",
        rgb_path=Path("unused.png"),
        depth_path=Path("unused_depth.png"),
        mask_path=Path("unused_mask.png"),
        intrinsics=np.eye(3),
        pose=pose,
        width=depth.shape[1],
        height=depth.shape[0],
    )
    frame._depth_m = depth.astype(np.float32)
    frame._valid_mask = valid.astype(bool)
    return frame


def _triangulated_pair(points, geometric_mask):
    count = len(points)
    pair = CandidatePair(1, 2, 1.0, 0.0)
    indices = np.arange(count, dtype=np.int32)
    feature_matches = PairFeatureMatches(
        pair=pair,
        feature_indices_a=indices,
        feature_indices_b=indices,
        points_a_xy=points,
        points_b_xy=points,
        descriptor_distances=np.ones(count, dtype=np.float32),
        counts=PairMatchCounts(count, count, count, count, count, count, count),
        matching_seconds=0.0,
    )
    geometric_count = int(geometric_mask.sum())
    return TriangulatedPair(
        feature_matches=feature_matches,
        points_world=np.zeros((count, 3)),
        depths_a=np.ones(count),
        depths_b=np.ones(count),
        reprojection_errors_a=np.zeros(count),
        reprojection_errors_b=np.zeros(count),
        triangulation_angles_degrees=np.full(count, 10.0),
        valid_mask=geometric_mask,
        counts=GeometryFilterCounts(count, count, count, geometric_count, geometric_count),
        processing_seconds=0.0,
    )


class BilinearSamplingTest(unittest.TestCase):
    def test_interpolates_depth_and_requires_only_weighted_mask_support(self):
        depth = np.array([[0.0, 10.0], [20.0, 30.0]])
        valid = np.array([[True, True], [True, False]])
        points = np.array([[0.25, 0.5], [0.0, 0.0], [1.0, 1.0], [-0.1, 0.0]])

        sampled, sampled_valid, in_bounds = _sample_bilinear(
            depth, valid, points, device="cpu"
        )

        np.testing.assert_allclose(sampled[:3], [12.5, 0.0, 30.0])
        np.testing.assert_array_equal(sampled_valid, [False, True, False, False])
        np.testing.assert_array_equal(in_bounds, [True, True, True, False])
        self.assertTrue(np.isnan(sampled[-1]))


class PairDepthFilteringTest(unittest.TestCase):
    def test_combines_geometry_mask_validity_and_depth_range(self):
        points = np.array(
            [
                [0.5, 0.5],
                [2.5, 0.5],
                [4.5, 0.5],
                [0.5, 2.5],
                [-0.1, 4.5],
                [2.5, 4.5],
            ]
        )
        depth_a = np.full((6, 6), 5.0)
        depth_b = np.full((6, 6), 6.0)
        valid_a = np.ones((6, 6), dtype=bool)
        valid_b = np.ones((6, 6), dtype=bool)
        valid_a[0, 2] = False
        depth_a[0:2, 4:6] = 1.5
        depth_b[2:4, 0:2] = 16.0
        geometric_mask = np.array([True, True, True, True, True, False])

        result = sample_and_filter_pair_depths(
            _triangulated_pair(points, geometric_mask),
            _frame(1, depth_a, valid_a),
            _frame(2, depth_b, valid_b),
            device="cpu",
        )

        self.assertEqual(result.counts.geometric, 5)
        self.assertEqual(result.counts.in_bounds, 4)
        self.assertEqual(result.counts.valid_mask, 3)
        self.assertEqual(result.counts.finite_depth, 3)
        self.assertEqual(result.counts.depth_range, 1)
        np.testing.assert_array_equal(
            result.valid_mask, [True, False, False, False, False, False]
        )
        self.assertEqual(result.monocular_depths_a[0], 5.0)
        self.assertEqual(result.monocular_depths_b[0], 6.0)


if __name__ == "__main__":
    unittest.main()
