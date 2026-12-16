import struct
import tempfile
import unittest
import zlib
from pathlib import Path

import numpy as np

from depth_refinement.scannetpp import cloud_scores, read_exr_depth


def write_exr(path, image, compression):
    """A minimal single-channel ('Y', half) scanline OpenEXR writer for the tests."""
    height, width = image.shape
    lines = {0: 1, 3: 16}[compression]

    def attribute(name, kind, value):
        return name.encode() + b"\0" + kind.encode() + b"\0" + struct.pack("<i", len(value)) + value

    window = struct.pack("<4i", 0, 0, width - 1, height - 1)
    header = b"\x76\x2f\x31\x01" + struct.pack("<I", 2) + b"".join([
        attribute("channels", "chlist", b"Y\0" + struct.pack("<i4s2i", 1, b"\0" * 4, 1, 1) + b"\0"),
        attribute("compression", "compression", bytes([compression])),
        attribute("dataWindow", "box2i", window),
        attribute("displayWindow", "box2i", window),
        attribute("lineOrder", "lineOrder", b"\0"),
    ]) + b"\0"
    chunks = []
    for row in range(0, height, lines):
        raw = image[row:row + lines].astype("<f2").tobytes()
        if compression == 3:
            values = np.frombuffer(raw, np.uint8)
            interleaved = np.concatenate([values[0::2], values[1::2]]).astype(np.int64)
            predicted = interleaved.copy()
            predicted[1:] = (interleaved[1:] - interleaved[:-1] + 128) & 0xFF
            raw = zlib.compress(predicted.astype(np.uint8).tobytes())
        chunks.append(struct.pack("<ii", row, len(raw)) + raw)
    position = len(header) + 8 * len(chunks)
    offsets = []
    for chunk in chunks:
        offsets.append(position)
        position += len(chunk)
    Path(path).write_bytes(header + struct.pack(f"<{len(chunks)}Q", *offsets) + b"".join(chunks))


class ReadExrDepthTest(unittest.TestCase):
    def test_round_trip(self):
        image = np.random.default_rng(0).uniform(0.5, 8.0, (37, 21)).astype(np.float16)
        image[3, 4] = 0
        for compression in (0, 3):
            with self.subTest(compression=compression), tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / "depth.exr"
                write_exr(path, image, compression)
                np.testing.assert_array_equal(read_exr_depth(path), image.astype(np.float32))


class CloudScoresTest(unittest.TestCase):
    def test_accuracy_completeness_f1(self):
        gt = np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0]], np.float32)
        points = np.array([[0, 0, 0.01], [1, 0, 0.04], [9, 9, 9]], np.float32)
        scores = cloud_scores(points, gt, [0.02, 0.05])
        np.testing.assert_allclose(scores["accuracy"], [1 / 3, 2 / 3])
        np.testing.assert_allclose(scores["completeness"], [1 / 4, 2 / 4])
        np.testing.assert_allclose(scores["f1_score"], [2 / 7, 4 / 7])

    def test_empty_reconstruction(self):
        scores = cloud_scores(np.zeros((0, 3), np.float32), np.zeros((5, 3), np.float32), [0.1])
        self.assertEqual(scores["f1_score"], [0.0])


if __name__ == "__main__":
    unittest.main()
