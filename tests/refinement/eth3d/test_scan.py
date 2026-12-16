import tempfile
import unittest
from pathlib import Path

import numpy as np

from depth_refinement.eth3d.scan import load_aligned_eth3d_scan


class Eth3dScanTest(unittest.TestCase):
    def test_subsamples_and_applies_meshlab_transform(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            points = np.array(
                [[0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0]], dtype="<f4"
            )
            header = (
                "ply\nformat binary_little_endian 1.0\n"
                "element vertex 4\nproperty float x\nproperty float y\n"
                "property float z\nend_header\n"
            ).encode("ascii")
            (root / "scan.ply").write_bytes(header + points.tobytes())
            (root / "scan_alignment.mlp").write_text(
                """<MeshLabProject><MeshGroup>
                <MLMesh filename="scan.ply"><MLMatrix44>
                1 0 0 10  0 1 0 20  0 0 1 30  0 0 0 1
                </MLMatrix44></MLMesh>
                </MeshGroup></MeshLabProject>""",
                encoding="utf8",
            )

            loaded = load_aligned_eth3d_scan(
                root / "scan_alignment.mlp", max_points=2
            )

        np.testing.assert_allclose(loaded, [[10, 20, 30], [12, 20, 30]])


if __name__ == "__main__":
    unittest.main()
