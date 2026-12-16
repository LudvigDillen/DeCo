import dataclasses
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

from depth_refinement.data import (
    CAMERA_Z_DEPTH,
    CameraPose,
    DepthFrame,
    DepthScene,
    PoseSet,
    _validate_image_coverage,
    load_eth3d_scene,
    select_training_split,
)


def _pose_with_center(center=(1.0, 2.0, 3.0)) -> CameraPose:
    camera_to_world = np.eye(4)
    camera_to_world[:3, 3] = center
    return CameraPose(np.linalg.inv(camera_to_world), camera_to_world)


class CameraPoseTest(unittest.TestCase):
    def test_scaled_pose_set_is_independent_and_original_is_immutable(self):
        original_pose = _pose_with_center()
        original = PoseSet({7: original_pose})
        scaled = original.scaled(2.5)

        np.testing.assert_allclose(original[7].camera_center, [1.0, 2.0, 3.0])
        np.testing.assert_allclose(scaled[7].camera_center, [2.5, 5.0, 7.5])
        np.testing.assert_allclose(scaled[7].world_to_camera[:3, 3], [-2.5, -5.0, -7.5])
        self.assertEqual(original.scale_from_original, 1.0)
        self.assertEqual(scaled.scale_from_original, 2.5)
        self.assertIsNot(original[7], scaled[7])
        self.assertFalse(original[7].camera_to_world.flags.writeable)
        with self.assertRaises(ValueError):
            original[7].camera_to_world[0, 3] = 12.0
        with self.assertRaises(TypeError):
            original.by_image_id[8] = original_pose

    def test_pose_rejects_non_rigid_rotation(self):
        world_to_camera = np.eye(4)
        world_to_camera[0, 0] = 2.0
        with self.assertRaisesRegex(ValueError, "not inverses|not orthonormal"):
            CameraPose(world_to_camera, np.linalg.inv(world_to_camera))


class FrameValidationTest(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary_directory.name)
        self.rgb_path = self.root / "frame.jpg"
        self.depth_path = self.root / "frame_depth.png"
        self.mask_path = self.root / "frame_mask.png"
        Image.fromarray(np.zeros((2, 3, 3), dtype=np.uint8)).save(self.rgb_path)
        self.intrinsics = np.array([[100.0, 0.0, 1.0], [0.0, 100.0, 0.5], [0.0, 0.0, 1.0]])

    def tearDown(self):
        self.temporary_directory.cleanup()

    def _frame(self) -> DepthFrame:
        return DepthFrame(
            image_id=1,
            camera_id=2,
            name="frame.jpg",
            rgb_path=self.rgb_path,
            depth_path=self.depth_path,
            mask_path=self.mask_path,
            intrinsics=self.intrinsics,
            pose=_pose_with_center(),
            width=3,
            height=2,
        )

    def test_loads_uint16_millimetres_as_masked_camera_z_metres(self):
        depth_mm = np.array([[1000, 2000, 0], [4000, 5000, 6000]], dtype=np.uint16)
        mask = np.array([[255, 0, 255], [255, 255, 255]], dtype=np.uint8)
        Image.fromarray(depth_mm).save(self.depth_path)
        Image.fromarray(mask).save(self.mask_path)

        depth_m, valid = self._frame().load_depth()

        np.testing.assert_allclose(depth_m, [[1.0, 0.0, 0.0], [4.0, 5.0, 6.0]])
        np.testing.assert_array_equal(
            valid,
            [[True, False, False], [True, True, True]],
        )
        self.assertEqual(CAMERA_Z_DEPTH, "camera_z")

    def test_float_depth_is_preferred_and_not_capped_at_65_metres(self):
        (self.root / "depth").mkdir()
        (self.root / "depth_float").mkdir()
        frame = dataclasses.replace(self._frame(), depth_path=self.root / "depth" / "frame.png")
        Image.fromarray(np.array([[1000, 0, 0], [4000, 5000, 6000]], dtype=np.uint16)).save(
            frame.depth_path
        )
        Image.fromarray(np.full((2, 3), 255, dtype=np.uint8)).save(self.mask_path)
        np.save(
            self.root / "depth_float" / "frame.npy",
            np.array([[1.0, 120.0, 0.0], [4.0, 5.0, 6.0]], dtype=np.float32),
        )

        depth_m, valid = frame.load_depth()

        np.testing.assert_allclose(depth_m, [[1.0, 120.0, 0.0], [4.0, 5.0, 6.0]])
        np.testing.assert_array_equal(valid, [[True, True, False], [True, True, True]])

    def test_scene_depth_scale_rescales_reloaded_depth(self):
        Image.fromarray(np.array([[1000, 2000, 0], [4000, 0, 0]], dtype=np.uint16)).save(
            self.depth_path
        )
        Image.fromarray(np.full((2, 3), 255, dtype=np.uint8)).save(self.mask_path)
        frame = self._frame()
        scene = DepthScene(
            name="scene", scene_dir=self.root, image_dir=self.root, colmap_dir=None,
            cache_dir=self.root, model_name="vggt-omega", depth_convention=CAMERA_Z_DEPTH,
            frames={1: frame}, original_poses=PoseSet({1: frame.pose}), load_seconds=0.0,
            metric_depth=False,
        )
        frame.load_depth()

        scene.apply_depth_scales({1: 0.5})
        depth_m, valid = frame.load_depth()

        np.testing.assert_allclose(depth_m, [[0.5, 1.0, 0.0], [2.0, 0.0, 0.0]])
        np.testing.assert_array_equal(valid, [[True, True, False], [True, False, False]])
        with self.assertRaisesRegex(ValueError, "cover exactly"):
            scene.apply_depth_scales({})

    def test_missing_explicit_mask_is_rejected(self):
        Image.fromarray(np.ones((2, 3), dtype=np.uint16)).save(self.depth_path)
        with self.assertRaisesRegex(FileNotFoundError, "validity mask"):
            self._frame().validate_depth_files()

    def test_resolution_mismatch_is_rejected(self):
        Image.fromarray(np.ones((4, 3), dtype=np.uint16)).save(self.depth_path)
        Image.fromarray(np.ones((2, 3), dtype=np.uint8)).save(self.mask_path)
        with self.assertRaisesRegex(ValueError, "Depth/RGB resolution mismatch"):
            self._frame().validate_depth_files()


class CoverageValidationTest(unittest.TestCase):
    def test_extra_rgb_without_pose_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            image_dir = Path(temporary_directory)
            Image.fromarray(np.zeros((1, 1, 3), dtype=np.uint8)).save(image_dir / "known.jpg")
            Image.fromarray(np.zeros((1, 1, 3), dtype=np.uint8)).save(image_dir / "extra.jpg")
            reconstruction = SimpleNamespace(
                images={1: SimpleNamespace(name="known.jpg")}
            )
            with self.assertRaisesRegex(ValueError, "1 RGBs have no pose"):
                _validate_image_coverage(reconstruction, image_dir)


class TrainingSplitTest(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.split_path = Path(self.temporary_directory.name) / "split.json"
        frames = {}
        poses = {}
        for image_id, name in enumerate(("a.JPG", "b.JPG", "c.JPG"), start=1):
            pose = _pose_with_center((float(image_id), 0.0, 0.0))
            poses[image_id] = pose
            frames[image_id] = DepthFrame(
                image_id=image_id, camera_id=1, name=name,
                rgb_path=Path(name), depth_path=Path("unused_depth.png"),
                mask_path=Path("unused_mask.png"), intrinsics=np.eye(3),
                pose=pose, width=2, height=2,
            )
        self.scene = DepthScene(
            name="counter", scene_dir=Path("unused"), image_dir=Path("unused"),
            colmap_dir=Path("unused"), cache_dir=Path("unused"),
            model_name="moge3-vitl", depth_convention=CAMERA_Z_DEPTH,
            frames=frames, original_poses=PoseSet(poses), load_seconds=0.0,
        )

    def tearDown(self):
        self.temporary_directory.cleanup()

    def _write_split(self, train, test):
        self.split_path.write_text(json.dumps({
            "train_filenames": [f"images_4/{name}" for name in train],
            "test_filenames": [f"images_4/{name}" for name in test],
        }))

    def test_only_training_frames_and_poses_enter_alignment(self):
        self._write_split(["a.JPG", "c.JPG"], ["b.JPG"])
        selected = select_training_split(self.scene, self.split_path)

        self.assertEqual(set(selected.frames), {1, 3})
        self.assertEqual(set(selected.original_poses.by_image_id), {1, 3})
        self.assertEqual(set(selected.scaled_pose_set(2).by_image_id), {1, 3})
        self.assertEqual(set(self.scene.frames), {1, 2, 3})
        self.assertEqual(set(self.scene.original_poses.by_image_id), {1, 2, 3})

    def test_rejects_overlap_and_missing_scene_images(self):
        self._write_split(["a.JPG", "b.JPG"], ["b.JPG", "c.JPG"])
        with self.assertRaisesRegex(ValueError, "overlap"):
            select_training_split(self.scene, self.split_path)

        self._write_split(["a.JPG"], ["b.JPG"])
        with self.assertRaisesRegex(ValueError, "missing=.*c.JPG"):
            select_training_split(self.scene, self.split_path)


class Eth3dLoadingTest(unittest.TestCase):
    def test_loads_metric_world_to_camera_poses_and_per_image_intrinsics(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            scene_dir = root / "eth3d_processed" / "courtyard"
            image_dir = scene_dir / "undistorted_images"
            intrinsics_dir = scene_dir / "undistorted_camera_params"
            pose_dir = scene_dir / "poses"
            cache_dir = root / "cache"
            for directory in (
                image_dir,
                intrinsics_dir,
                pose_dir,
                cache_dir / "depth",
                cache_dir / "depth_float",
                cache_dir / "mask",
            ):
                directory.mkdir(parents=True)

            for index, stem in enumerate(("frame_b", "frame_a")):
                Image.fromarray(np.zeros((2, 3, 3), dtype=np.uint8)).save(
                    image_dir / f"{stem}.jpg"
                )
                np.save(
                    intrinsics_dir / f"{stem}.npy",
                    np.array([100.0 + index, 101.0 + index, 1.0, 0.5]),
                )
                camera_to_world = np.eye(4)
                camera_to_world[:3, 3] = [index + 1.0, 2.0, 3.0]
                np.save(pose_dir / f"{stem}.npy", np.linalg.inv(camera_to_world))
                Image.fromarray(np.full((2, 3), 2000, dtype=np.uint16)).save(
                    cache_dir / "depth" / f"{stem}.png"
                )
                Image.fromarray(np.full((2, 3), 255, dtype=np.uint8)).save(
                    cache_dir / "mask" / f"{stem}.png"
                )
                np.save(cache_dir / "depth_float" / f"{stem}.npy", np.full((2, 3), 2.0, np.float32))

            scene = load_eth3d_scene(
                "courtyard",
                dataset_root=root,
                cache_dir=cache_dir,
                build_if_missing=False,
            )

            self.assertEqual(scene.dataset_name, "eth3d")
            self.assertEqual([frame.name for frame in scene], ["frame_a.jpg", "frame_b.jpg"])
            frame_a = next(frame for frame in scene if frame.name == "frame_a.jpg")
            np.testing.assert_allclose(frame_a.intrinsics, [[101, 0, 1], [0, 102, 0.5], [0, 0, 1]])
            np.testing.assert_allclose(frame_a.camera_to_world[:3, 3], [2, 2, 3])
            depth, valid = frame_a.load_depth()
            np.testing.assert_allclose(depth, 2.0)
            self.assertTrue(valid.all())


if __name__ == "__main__":
    unittest.main()
