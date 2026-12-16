import unittest
from pathlib import Path

import numpy as np
import torch

from depth_refinement.data import CameraPose, DepthFrame
from depth_refinement.optimization.optimizer import DepthOptimizationResult
from depth_refinement.point_cloud import lift_depth_to_world, refine_depth_map


class LiftDepthToWorldTest(unittest.TestCase):
    def setUp(self):
        pose = CameraPose(np.eye(4), np.eye(4))
        self.frame = DepthFrame(
            image_id=1,
            camera_id=1,
            name="frame.png",
            rgb_path=Path("unused.png"),
            depth_path=Path("unused_depth.png"),
            mask_path=Path("unused_mask.png"),
            intrinsics=np.eye(3),
            pose=pose,
            width=2,
            height=1,
        )

    def test_does_not_modify_input_mask(self):
        pose = CameraPose(np.eye(4), np.eye(4))
        depth = np.array([[1.0, 20.0]], dtype=np.float32)
        mask = np.array([[True, True]])

        points, _, _ = lift_depth_to_world(
            self.frame, pose, depth, mask, stride=1, max_depth=10.0
        )

        self.assertEqual(len(points), 1)
        np.testing.assert_array_equal(mask, [[True, True]])

    def test_refine_depth_map_uses_shared_torch_interface(self):
        refinement = DepthOptimizationResult(
            image_ids=(1,),
            alpha=torch.full((1, 1, 1), 2.0),
            beta=torch.ones((1, 1, 1)),
            optimization_size=(1, 1),
            iterations_completed=1,
            final_pair_count=1,
            processing_seconds=0.0,
        )

        depth, valid = refine_depth_map(
            self.frame,
            np.array([[3.0, 4.0]], dtype=np.float32),
            np.array([[True, False]]),
            refinement,
            device="cpu",
        )

        np.testing.assert_array_equal(depth, [[7.0, 0.0]])
        np.testing.assert_array_equal(valid, [[True, False]])


if __name__ == "__main__":
    unittest.main()
