import unittest
from types import SimpleNamespace

import numpy as np

from depth_refinement.scale.estimate import aggregate_scene_scale, estimate_pair_scale


def _depth_filtered_pair(valid_mask):
    return SimpleNamespace(
        valid_mask=np.asarray(valid_mask),
        monocular_depths_a=np.array([2.0, 6.0, 20.0]),
        monocular_depths_b=np.array([8.0, 8.0, 20.0]),
        triangulated_pair=SimpleNamespace(
            depths_a=np.array([1.0, 2.0, 4.0]),
            depths_b=np.array([2.0, 4.0, 5.0]),
        ),
    )


class PairScaleEstimateTest(unittest.TestCase):
    def test_uses_two_observations_per_valid_match(self):
        result = estimate_pair_scale(_depth_filtered_pair([True, True, False]))

        np.testing.assert_array_equal(result.match_indices, [0, 1])
        np.testing.assert_allclose(result.scale_observations_a, [2.0, 3.0])
        np.testing.assert_allclose(result.scale_observations_b, [4.0, 2.0])
        np.testing.assert_allclose(result.relative_disagreements, [2 / 3, 0.4])
        self.assertEqual(result.pair_scale, 2.5)
        self.assertFalse(result.scale_observations_a.flags.writeable)

    def test_rejects_pair_without_valid_matches(self):
        with self.assertRaisesRegex(ValueError, "without valid depth matches"):
            estimate_pair_scale(_depth_filtered_pair([False, False, False]))


def _pair_estimate(pair_scale, image_id_a, image_id_b, scales_a, scales_b):
    pair = SimpleNamespace(image_id_a=image_id_a, image_id_b=image_id_b)
    return SimpleNamespace(
        pair_scale=pair_scale,
        scale_observations_a=np.asarray(scales_a),
        scale_observations_b=np.asarray(scales_b),
        depth_filtered_pair=SimpleNamespace(
            triangulated_pair=SimpleNamespace(
                feature_matches=SimpleNamespace(pair=pair)
            )
        ),
    )


class SceneScaleEstimateTest(unittest.TestCase):
    def test_gives_each_pair_one_vote_and_reports_per_image_distributions(self):
        result = aggregate_scene_scale(
            [
                _pair_estimate(2.0, 1, 2, [1.0, 2.0], [3.0]),
                _pair_estimate(5.0, 1, 3, [4.0], [6.0]),
                _pair_estimate(100.0, 4, 5, np.full(100, 100.0), [100.0]),
            ]
        )

        self.assertEqual(result.scene_scale, 5.0)
        self.assertEqual(result.pair_distribution.count, 3)
        self.assertEqual(result.pair_distribution.q25, 3.5)
        self.assertEqual(result.pair_distribution.q75, 52.5)
        self.assertEqual(result.pair_distribution.mad, 3.0)
        self.assertEqual(result.per_image[1].count, 3)
        self.assertEqual(result.per_image[1].median, 2.0)
        self.assertEqual(result.per_image[1].q25, 1.5)
        self.assertEqual(result.per_image[1].q75, 3.0)
        with self.assertRaises(TypeError):
            result.per_image[6] = result.per_image[1]

    def test_rejects_empty_pair_set(self):
        with self.assertRaisesRegex(ValueError, "without valid pairs"):
            aggregate_scene_scale([])


if __name__ == "__main__":
    unittest.main()
