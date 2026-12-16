"""ScanNet++ ground truth for the multi-view depth evaluation.

ScanNet++ ships, per DSLR image, a depth map rendered from the laser-scan mesh
(``<scene>/rendered_depth/<image>.exr``, metres, 0 where the mesh is not hit) on
the undistorted image grid. The ``epo`` environment's OpenCV is built without
OpenEXR, so :func:`read_exr_depth` decodes the files directly; it covers the
scanline single-channel files ScanNet++ uses (half or float, uncompressed or
zlib-compressed).
"""

from __future__ import annotations

import struct
import zlib
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

_PIXEL_TYPES = {1: np.dtype("<f2"), 2: np.dtype("<f4")}  # HALF, FLOAT
_LINES_PER_CHUNK = {0: 1, 2: 1, 3: 16}  # NO, ZIPS, ZIP compression


def _header(data: bytes) -> tuple[dict[str, bytes], int]:
    if data[:4] != b"\x76\x2f\x31\x01":
        raise ValueError("Not an OpenEXR file")
    if struct.unpack_from("<I", data, 4)[0] & 0x1A00:  # tiled, deep or multipart
        raise ValueError("Only single-part scanline OpenEXR files are supported")
    attributes, position = {}, 8
    while data[position] != 0:
        end = data.index(b"\0", position)
        name = data[position:end].decode()
        position = data.index(b"\0", end + 1) + 1  # skip the type name
        size = struct.unpack_from("<i", data, position)[0]
        attributes[name] = data[position + 4:position + 4 + size]
        position += 4 + size
    return attributes, position + 1


def _channels(chlist: bytes) -> list[tuple[str, int]]:
    channels, position = [], 0
    while chlist[position] != 0:
        end = chlist.index(b"\0", position)
        name = chlist[position:end].decode()
        pixel_type, _, x_sampling, y_sampling = struct.unpack_from("<i4s2i", chlist, end + 1)
        if (x_sampling, y_sampling) != (1, 1):
            raise ValueError("Subsampled OpenEXR channels are not supported")
        channels.append((name, pixel_type))
        position = end + 1 + 16
    return channels


def _unzip(chunk: bytes, size: int) -> bytes:
    """OpenEXR ZIP(S): zlib, then undo the byte predictor and the even/odd interleave."""
    if len(chunk) == size:  # stored uncompressed when compression would not help
        return chunk
    values = np.frombuffer(zlib.decompress(chunk), np.uint8)
    values = np.cumsum(values.astype(np.int64) - 128, dtype=np.int64)
    values = ((values + 128) & 0xFF).astype(np.uint8)  # first byte has no -128 offset
    out = np.empty_like(values)
    half = (len(values) + 1) // 2
    out[0::2], out[1::2] = values[:half], values[half:]
    return out.tobytes()


def read_exr_depth(path: str | Path) -> np.ndarray:
    """The single channel of a scanline OpenEXR file as float32 (H, W)."""
    data = Path(path).read_bytes()
    attributes, position = _header(data)
    channels = _channels(attributes["channels"])
    if len(channels) != 1 or channels[0][1] not in _PIXEL_TYPES:
        raise ValueError(f"Expected one half or float channel, got {channels}: {path}")
    dtype = _PIXEL_TYPES[channels[0][1]]
    compression = attributes["compression"][0]
    if compression not in _LINES_PER_CHUNK:
        raise ValueError(f"Unsupported OpenEXR compression {compression}: {path}")
    x_min, y_min, x_max, y_max = struct.unpack("<4i", attributes["dataWindow"])
    width, height = x_max - x_min + 1, y_max - y_min + 1
    lines = _LINES_PER_CHUNK[compression]
    chunks = -(-height // lines)
    offsets = struct.unpack_from(f"<{chunks}Q", data, position)
    image = np.empty((height, width), dtype)
    for offset in offsets:
        y, size = struct.unpack_from("<ii", data, offset)
        row = y - y_min
        count = min(lines, height - row)
        expected = count * width * dtype.itemsize
        chunk = data[offset + 8:offset + 8 + size]
        raw = chunk if compression == 0 else _unzip(chunk, expected)
        image[row:row + count] = np.frombuffer(raw, dtype, count * width).reshape(count, width)
    return image.astype(np.float32)


def cloud_scores(points: np.ndarray, gt_points: np.ndarray, tolerances) -> dict[str, list[float]]:
    """Accuracy, completeness and F1 of ``points`` against ``gt_points`` at each tolerance.

    Accuracy: fraction of reconstructed points within the tolerance of a GT point;
    completeness: fraction of GT points within the tolerance of a reconstructed point.
    """
    tolerances = np.asarray(tolerances, dtype=np.float64)
    if len(points) == 0:
        zeros = [0.0] * len(tolerances)
        return {"accuracy": zeros, "completeness": zeros, "f1_score": zeros}
    to_gt, _ = cKDTree(gt_points).query(points, distance_upper_bound=tolerances.max(), workers=-1)
    to_points, _ = cKDTree(points).query(gt_points, distance_upper_bound=tolerances.max(), workers=-1)
    accuracy = (to_gt[:, None] <= tolerances).mean(0)
    completeness = (to_points[:, None] <= tolerances).mean(0)
    denominator = np.where(accuracy + completeness > 0, accuracy + completeness, 1.0)
    f1 = 2 * accuracy * completeness / denominator
    return {"accuracy": accuracy.tolist(), "completeness": completeness.tolist(),
            "f1_score": f1.tolist()}
