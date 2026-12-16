import unittest
from pathlib import Path

import numpy as np

from depth_refinement.cli import parse_args
from depth_refinement.data import CameraPose, DepthFrame
from depth_refinement.visualization.rerun import lift_depth_to_world


class ScaledDepthLiftingTest(unittest.TestCase):
    def test_entropy_is_opt_in(self):
        self.assertFalse(parse_args(["stump"]).compute_entropy)
        self.assertTrue(parse_args(["stump", "--compute-entropy"]).compute_entropy)

    def test_uses_supplied_scaled_pose_for_world_points(self):
        camera_to_world = np.eye(4)
        camera_to_world[0, 3] = 1.0
        pose = CameraPose(np.linalg.inv(camera_to_world), camera_to_world).scaled(3.0)
        frame = DepthFrame(
            image_id=1,
            camera_id=1,
            name="frame.png",
            rgb_path=Path("unused.png"),
            depth_path=Path("unused_depth.png"),
            mask_path=Path("unused_mask.png"),
            intrinsics=np.eye(3),
            pose=CameraPose(np.eye(4), np.eye(4)),
            width=1,
            height=1,
        )

        points, rows, columns = lift_depth_to_world(
            frame,
            pose,
            np.array([[2.0]], dtype=np.float32),
            np.array([[True]]),
            stride=1,
            max_depth=10.0,
        )

        np.testing.assert_allclose(points, [[3.0, 0.0, 2.0]])
        np.testing.assert_array_equal(rows, [0])
        np.testing.assert_array_equal(columns, [0])


if __name__ == "__main__":
    unittest.main()
