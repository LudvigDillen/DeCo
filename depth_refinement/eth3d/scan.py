"""Lightweight loading of aligned ETH3D laser scans for visualization."""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np


_PLY_DTYPES = {
    "char": "i1",
    "uchar": "u1",
    "short": "<i2",
    "ushort": "<u2",
    "int": "<i4",
    "uint": "<u4",
    "float": "<f4",
    "double": "<f8",
}


@dataclass(frozen=True)
class _PlyVertices:
    path: Path
    count: int
    data_offset: int
    dtype: np.dtype


def _read_ply_vertices(path: Path) -> _PlyVertices:
    """Read enough of a binary PLY header to memory-map its vertices."""
    vertex_count = None
    vertex_properties: list[tuple[str, str]] = []
    current_element = None
    with path.open("rb") as ply_file:
        if ply_file.readline().strip() != b"ply":
            raise ValueError(f"Not a PLY file: {path}")
        while True:
            raw_line = ply_file.readline()
            if not raw_line:
                raise ValueError(f"Incomplete PLY header: {path}")
            parts = raw_line.decode("ascii").strip().split()
            if not parts:
                continue
            if parts[:2] == ["format", "binary_little_endian"]:
                pass
            elif parts[0] == "format":
                raise ValueError(f"Only binary little-endian PLY is supported: {path}")
            elif parts[0] == "element":
                current_element = parts[1]
                if current_element == "vertex":
                    vertex_count = int(parts[2])
            elif parts[0] == "property" and current_element == "vertex":
                if parts[1] == "list" or parts[1] not in _PLY_DTYPES:
                    raise ValueError(
                        f"Unsupported vertex property in {path}: {raw_line!r}"
                    )
                vertex_properties.append((parts[2], _PLY_DTYPES[parts[1]]))
            elif parts[0] == "end_header":
                data_offset = ply_file.tell()
                break

    if vertex_count is None or not {"x", "y", "z"}.issubset(
        name for name, _ in vertex_properties
    ):
        raise ValueError(f"PLY has no XYZ vertex element: {path}")
    return _PlyVertices(
        path=path,
        count=vertex_count,
        data_offset=data_offset,
        dtype=np.dtype(vertex_properties),
    )


def load_aligned_eth3d_scan(
    project_path: Path,
    *,
    max_points: int = 500_000,
) -> np.ndarray:
    """Load a deterministic subsample of an ETH3D MeshLab scan project."""
    if max_points < 1:
        raise ValueError("max_points must be positive")
    project_path = Path(project_path)
    scan_entries = []
    for mesh in ET.parse(project_path).getroot().iter("MLMesh"):
        matrix_node = mesh.find("MLMatrix44")
        if matrix_node is None or matrix_node.text is None:
            raise ValueError(f"Missing scan transform in {project_path}")
        matrix = np.fromstring(matrix_node.text, sep=" ", dtype=np.float64)
        if matrix.size != 16:
            raise ValueError(f"Invalid scan transform in {project_path}")
        vertices = _read_ply_vertices(project_path.parent / mesh.attrib["filename"])
        scan_entries.append((vertices, matrix.reshape(4, 4)))

    total_points = sum(vertices.count for vertices, _ in scan_entries)
    stride = max(1, math.ceil(total_points / max_points))
    aligned_parts = []
    for vertices, transform in scan_entries:
        mapped = np.memmap(
            vertices.path,
            mode="r",
            dtype=vertices.dtype,
            offset=vertices.data_offset,
            shape=(vertices.count,),
        )
        sampled = mapped[::stride]
        points = np.column_stack((sampled["x"], sampled["y"], sampled["z"]))
        points = points @ transform[:3, :3].T + transform[:3, 3]
        aligned_parts.append(points[np.isfinite(points).all(axis=1)].astype(np.float32))
    if not aligned_parts:
        return np.empty((0, 3), dtype=np.float32)
    aligned = np.concatenate(aligned_parts, axis=0)
    if len(aligned) > max_points:
        indices = np.linspace(0, len(aligned) - 1, max_points, dtype=np.int64)
        aligned = aligned[indices]
    return aligned
