import importlib.util
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image

from depth_refinement.scale.features import SiftFeatureMatcher, _ratio_matches
from depth_refinement.scale.pairs import CandidatePair


_HAS_CV2 = importlib.util.find_spec("cv2") is not None


def _pair():
    return CandidatePair(
        image_id_a=1,
        image_id_b=2,
        camera_center_distance=1.0,
        optical_axis_angle_degrees=0.0,
    )


@unittest.skipUnless(_HAS_CV2, "OpenCV with SIFT is required")
class SiftFeatureMatcherTest(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        root = Path(self.temporary_directory.name)
        random = np.random.default_rng(7)
        image = random.integers(0, 256, size=(192, 256), dtype=np.uint8)
        first_path = root / "first.png"
        second_path = root / "second.png"
        Image.fromarray(image).save(first_path)
        Image.fromarray(image).save(second_path)
        self.frames = {
            1: SimpleNamespace(rgb_path=first_path),
            2: SimpleNamespace(rgb_path=second_path),
        }

    def tearDown(self):
        self.temporary_directory.cleanup()

    def test_extracts_once_and_retains_mutual_ratio_matches(self):
        matcher = SiftFeatureMatcher(
            self.frames,
            max_features=256,
            ratio_threshold=0.8,
        )

        first_batch = matcher.match_pairs([_pair()])
        second_batch = matcher.match_pairs([_pair()])
        result = first_batch.pair_matches[0]

        self.assertEqual(first_batch.newly_extracted_image_ids, (1, 2))
        self.assertEqual(second_batch.newly_extracted_image_ids, ())
        self.assertGreater(result.counts.features_a, 0)
        self.assertEqual(result.counts.features_a, result.counts.features_b)
        self.assertEqual(result.counts.forward_ratio, result.counts.reverse_ratio)
        self.assertEqual(result.counts.mutual, result.counts.forward_ratio)
        self.assertEqual(len(result), len(second_batch.pair_matches[0]))
        np.testing.assert_allclose(result.points_a_xy, result.points_b_xy)
        self.assertFalse(result.points_a_xy.flags.writeable)
        self.assertFalse(result.descriptor_distances.flags.writeable)

    def test_rejects_invalid_ratio_and_feature_limit(self):
        with self.assertRaisesRegex(ValueError, "max_features"):
            SiftFeatureMatcher(self.frames, max_features=0)
        with self.assertRaisesRegex(ValueError, "ratio_threshold"):
            SiftFeatureMatcher(self.frames, ratio_threshold=1.0)

    def test_ratio_test_skips_malformed_knn_rows(self):
        import cv2

        best = cv2.DMatch(_queryIdx=1, _trainIdx=2, _distance=0.1)
        second = cv2.DMatch(_queryIdx=1, _trainIdx=3, _distance=0.3)
        accepted, two_neighbor_count, malformed_count = _ratio_matches(
            [(best, second), (best,), best, ((best,), (second,))], 0.8
        )

        self.assertEqual(accepted, {1: (2, best.distance)})
        self.assertEqual(two_neighbor_count, 1)
        self.assertEqual(malformed_count, 2)

    def test_ratio_test_skips_matches_with_unreadable_fields(self):
        class BrokenMatch(SimpleNamespace):
            @property
            def distance(self):
                raise AttributeError("'tuple' object has no attribute 'distance'")

        best = SimpleNamespace(queryIdx=1, trainIdx=2, distance=0.1)
        second = SimpleNamespace(queryIdx=1, trainIdx=3, distance=0.3)
        broken = BrokenMatch()
        with patch(
            "depth_refinement.scale.features._load_cv2",
            return_value=SimpleNamespace(DMatch=SimpleNamespace),
        ):
            accepted, two_neighbor_count, malformed_count = _ratio_matches(
                [(broken, second), (best, broken), (best, second)], 0.8
            )

        self.assertEqual(accepted, {1: (2, best.distance)})
        self.assertEqual(two_neighbor_count, 1)
        self.assertEqual(malformed_count, 2)


if __name__ == "__main__":
    unittest.main()
