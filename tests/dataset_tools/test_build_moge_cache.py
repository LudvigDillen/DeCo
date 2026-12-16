import importlib.util
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np


_MODULE_PATH = Path(__file__).resolve().parents[2] / "datasets" / "build_moge_cache.py"
_SPEC = importlib.util.spec_from_file_location("build_moge_cache", _MODULE_PATH)
build_moge_cache = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(build_moge_cache)


class FocalLoadingTest(unittest.TestCase):
    def test_reads_both_focals_from_vector_and_matrix_intrinsics(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            intrinsics_dir = Path(temporary_directory)
            np.save(
                intrinsics_dir / "vector.npy",
                np.array([400.0, 500.0, 20.0, 30.0]),
            )
            np.save(
                intrinsics_dir / "matrix.npy",
                np.array(
                    [[600.0, 0.0, 20.0], [0.0, 700.0, 30.0], [0.0, 0.0, 1.0]]
                ),
            )

            self.assertEqual(
                build_moge_cache.read_image_focals(intrinsics_dir, "vector"),
                (400.0, 500.0),
            )
            self.assertAlmostEqual(
                build_moge_cache.horizontal_fov_degrees(
                    800, build_moge_cache.read_image_focals(intrinsics_dir, "vector")[0]
                ),
                90.0,
            )
            self.assertEqual(
                build_moge_cache.read_image_focals(intrinsics_dir, "matrix"),
                (600.0, 700.0),
            )

    def test_reads_and_downsamples_both_colmap_focals(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            colmap_dir = Path(temporary_directory)
            with (colmap_dir / "cameras.bin").open("wb") as handle:
                handle.write(struct.pack("<Q", 1))
                handle.write(struct.pack("<iiQQ", 1, 1, 1600, 1200))
                handle.write(struct.pack("<dddd", 1200.0, 1000.0, 800.0, 600.0))

            self.assertEqual(
                build_moge_cache.read_colmap_focals(colmap_dir, downsample=4),
                (300.0, 250.0),
            )


if __name__ == "__main__":
    unittest.main()
