import unittest

import numpy as np

from depth_refinement.data import CameraPose, PoseSet
from depth_refinement.scale.pairs import (
    CandidatePairSampler,
    build_candidate_pair_graph,
)


def _camera_pose(center, optical_axis_angle_degrees=0.0):
    angle = np.radians(optical_axis_angle_degrees)
    camera_to_world = np.eye(4)
    camera_to_world[:3, :3] = np.array(
        [
            [np.cos(angle), 0.0, np.sin(angle)],
            [0.0, 1.0, 0.0],
            [-np.sin(angle), 0.0, np.cos(angle)],
        ]
    )
    camera_to_world[:3, 3] = center
    return CameraPose(np.linalg.inv(camera_to_world), camera_to_world)


def _pose_set(centers, angles=None):
    if angles is None:
        angles = [0.0] * len(centers)
    return PoseSet(
        {
            image_id: _camera_pose(center, angle)
            for image_id, (center, angle) in enumerate(zip(centers, angles), start=1)
        }
    )


class CandidatePairGraphTest(unittest.TestCase):
    def test_uses_union_of_nearest_neighbors_and_filters_axis_angle(self):
        poses = _pose_set(
            [[0, 0, 0], [1, 0, 0], [4, 0, 0], [10, 0, 0]],
            [0, 0, 0, 90],
        )

        graph = build_candidate_pair_graph(
            poses,
            neighbors_per_image=1,
            max_optical_axis_angle_degrees=45,
        )

        self.assertEqual(graph.neighbor_pair_count, 3)
        self.assertEqual(graph.angle_rejected_pair_count, 1)
        self.assertEqual([pair.key for pair in graph.pairs], [(1, 2), (2, 3)])
        self.assertEqual(graph.neighbors[1], (2,))
        self.assertEqual(graph.neighbors[2], (1, 3))

    def test_uniform_scaling_does_not_change_candidate_pairs(self):
        centers = np.array([[0, 0, 0], [1, 0, 0], [4, 0, 0], [10, 0, 0]])
        graph = build_candidate_pair_graph(_pose_set(centers), neighbors_per_image=1)
        scaled_graph = build_candidate_pair_graph(
            _pose_set(centers * 17.0), neighbors_per_image=1
        )

        self.assertEqual(
            [pair.key for pair in graph.pairs],
            [pair.key for pair in scaled_graph.pairs],
        )

    def test_does_not_filter_zero_camera_center_distance(self):
        graph = build_candidate_pair_graph(
            _pose_set([[0, 0, 0], [0, 0, 0]]),
            neighbors_per_image=1,
        )

        self.assertEqual(len(graph), 1)
        self.assertEqual(graph.pairs[0].camera_center_distance, 0.0)

    def test_rejects_invalid_configuration(self):
        poses = _pose_set([[0, 0, 0], [1, 0, 0]])
        with self.assertRaisesRegex(ValueError, "neighbors_per_image"):
            build_candidate_pair_graph(poses, neighbors_per_image=0)
        with self.assertRaisesRegex(ValueError, "max_optical_axis_angle"):
            build_candidate_pair_graph(poses, max_optical_axis_angle_degrees=0)


class CandidatePairSamplerTest(unittest.TestCase):
    def setUp(self):
        self.graph = build_candidate_pair_graph(
            _pose_set([[index, 0, 0] for index in range(6)]),
            neighbors_per_image=5,
        )

    def test_each_image_is_used_at_most_once_per_cycle(self):
        sampler = CandidatePairSampler(self.graph, seed=4)

        first_batch = sampler.sample(3)
        first_cycle_images = [
            image_id
            for pair in first_batch.pairs
            for image_id in pair.key
        ]
        self.assertEqual(first_batch.cycle_indices, (1, 1, 1))
        self.assertEqual(len(first_cycle_images), len(set(first_cycle_images)))

        second_batch = sampler.sample(2)
        self.assertTrue(all(cycle_index == 2 for cycle_index in second_batch.cycle_indices))
        all_keys = [pair.key for pair in first_batch.pairs + second_batch.pairs]
        self.assertEqual(len(all_keys), len(set(all_keys)))

    def test_seed_replays_pair_sequence_across_calls(self):
        first = CandidatePairSampler(self.graph, seed=123)
        second = CandidatePairSampler(self.graph, seed=123)

        first_batches = first.sample(4), first.sample(4)
        second_batches = second.sample(4), second.sample(4)

        self.assertEqual(
            [[pair.key for pair in batch.pairs] for batch in first_batches],
            [[pair.key for pair in batch.pairs] for batch in second_batches],
        )
        self.assertEqual(
            [batch.cycle_indices for batch in first_batches],
            [batch.cycle_indices for batch in second_batches],
        )

    def test_stops_when_all_unique_pairs_are_exhausted(self):
        graph = build_candidate_pair_graph(
            _pose_set([[0, 0, 0], [1, 0, 0], [2, 0, 0]]),
            neighbors_per_image=2,
        )
        batch = CandidatePairSampler(graph, seed=0).sample(10)

        self.assertEqual(len(batch), 3)
        self.assertEqual(len({pair.key for pair in batch.pairs}), 3)
        self.assertTrue(batch.exhausted)

    def test_rejects_negative_request(self):
        with self.assertRaisesRegex(ValueError, "cannot be negative"):
            CandidatePairSampler(self.graph).sample(-1)


if __name__ == "__main__":
    unittest.main()
