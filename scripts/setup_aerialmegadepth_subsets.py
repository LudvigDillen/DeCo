#!/usr/bin/env python3
"""Image sets of AerialMegaDepth scenes, laid out as prepare_epo_aerialmegadepth.py and
``evaluate_multiview.py --dataset aerialmegadepth`` read them.

Per scene, only the aerial (Google Earth) frames ``<scene>_<index>.jpeg`` of the metric localized
model ``sfm_output_localization/sfm_superpoint+superglue/localized_dense_metric``. A set of n
frames grows from a random frame by adding random frames that share at least ``--min-shared``
GT 3D points with a frame already in the set, so every set is connected. Set
``<scene>_n<n>_d<draw>`` becomes ``<output>/subsets/<set>/`` with ``images/`` (links),
``gt_sparse/`` (COLMAP text model of the set's GT poses, one camera per image) and
``depth/<stem>.npy`` (links into ``<output>/depth/<scene>/``: the GT MVS depth at half
resolution, zero where invalid or beyond ``--max-depth-ratio`` times the image's median).
``<output>/subsets.json`` lists the sets. Needs h5py.
"""

import argparse
import json
import os
from pathlib import Path

import h5py
import numpy as np
from scipy import sparse

MODEL = "sfm_output_localization/sfm_superpoint+superglue/localized_dense_metric"


def read_text_model(path):
    """``{camera_id: line}``, ``{name: (header line, point3D ids)}`` of a COLMAP text model."""
    cameras = {line.split()[0]: line for line in (path / "cameras.txt").read_text().splitlines()
               if line.strip() and not line.startswith("#")}
    lines = [line for line in (path / "images.txt").read_text().splitlines() if not line.startswith("#")]
    images = {}
    for header, points in zip(lines[0::2], lines[1::2]):
        ids = np.array(points.split()[2::3], dtype=np.int64)
        images[header.split()[9]] = (header, ids[ids >= 0])
    return cameras, images


def covisibility(point_ids):
    """Shared GT 3D points between every two images, ``[n, n]``."""
    rows = np.concatenate([np.full(len(ids), i) for i, ids in enumerate(point_ids)])
    columns = np.concatenate(point_ids)
    incidence = sparse.csr_matrix((np.ones(len(rows), np.int32), (rows, columns)),
                                  shape=(len(point_ids), columns.max() + 1))
    incidence.data[:] = 1  # a point observed twice in one image counts once
    return (incidence @ incidence.T).toarray()


def grow(rng, adjacency, size, attempts=1000):
    """Indices of a random connected set of ``size`` images."""
    for _ in range(attempts):
        chosen = [int(rng.integers(len(adjacency)))]
        reach = adjacency[chosen[0]].copy()
        member = np.zeros(len(adjacency), bool)
        member[chosen[0]] = True
        while len(chosen) < size:
            candidates = np.flatnonzero(reach & ~member)
            if not len(candidates):
                break
            index = int(rng.choice(candidates))
            chosen.append(index)
            member[index] = True
            reach |= adjacency[index]
        if len(chosen) == size:
            return sorted(chosen)
    raise RuntimeError(f"No connected set of {size} images in {attempts} attempts")


def convert_depth(source, target, max_ratio):
    with h5py.File(source, "r") as handle:
        depth = np.asarray(handle["depth"], dtype=np.float32)
    valid = np.isfinite(depth) & (depth > 0)
    if valid.any():
        valid &= depth < max_ratio * np.median(depth[valid])
    np.save(target, np.where(valid, depth, 0).astype(np.float32)[::2, ::2])


def sample_subsets(scene, images, args):
    names = sorted(name for name in images if name.startswith(f"{scene}_"))
    adjacency = covisibility([images[name][1] for name in names]) >= args.min_shared
    np.fill_diagonal(adjacency, False)
    print(f"{scene}: {len(names)} aerial frames, median {int(np.median(adjacency.sum(1)))} "
          f"neighbours sharing >= {args.min_shared} points", flush=True)
    rng = np.random.default_rng([args.seed, int(scene)])
    for size in args.sizes:
        for draw in range(args.small_draws if size <= args.small_size else args.draws):
            chosen = [names[i] for i in grow(rng, adjacency, size)]
            yield {"name": f"{scene}_n{size:03d}_d{draw}", "scene": scene,
                   "size": size, "images": chosen}
        print(f"  size {size}: done", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    dataset_root = os.environ.get("AMD_ROOT") or None
    parser.add_argument("--dataset-root", type=Path, default=dataset_root,
                        required=dataset_root is None,
                        help="Directory containing the extracted scenes (or set AMD_ROOT)")
    parser.add_argument("--scenes", nargs="+", default=["0015", "0022"])
    parser.add_argument("--output", type=Path, default=Path("out/aerialmegadepth_val"))
    parser.add_argument("--sizes", type=int, nargs="+",
                        default=[2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 150])
    parser.add_argument("--draws", type=int, default=4, help="Sets per size and scene")
    parser.add_argument("--small-draws", type=int, default=8, help="Sets per size and scene up to --small-size")
    parser.add_argument("--small-size", type=int, default=8)
    parser.add_argument("--min-shared", type=int, default=100,
                        help="GT 3D points a new frame shares with some frame of the set")
    parser.add_argument("--max-depth-ratio", type=float, default=20.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--manifest", type=Path,
                        help="Materialize the exact image selections in an existing subsets.json")
    args = parser.parse_args()
    if not args.dataset_root.is_dir():
        parser.error(f"AerialMegaDepth directory does not exist: {args.dataset_root}")
    saved = json.loads(args.manifest.read_text()) if args.manifest else None

    listing = []
    for scene in args.scenes:
        model = args.dataset_root / scene / MODEL
        cameras, images = read_text_model(model / "sparse-txt")
        depth_store = (args.output / "depth" / scene).resolve()
        depth_store.mkdir(parents=True, exist_ok=True)
        selections = (sample_subsets(scene, images, args) if saved is None
                      else (entry for entry in saved if entry["scene"] == scene))
        for subset in selections:
            name, chosen = subset["name"], subset["images"]
            if (not name.startswith(f"{scene}_n") or Path(name).name != name
                    or len(chosen) != subset["size"] or len(set(chosen)) != len(chosen)
                    or any(Path(image).name != image for image in chosen)):
                parser.error(f"Invalid image set in manifest: {name}")
            if missing := set(chosen) - images.keys():
                parser.error(f"{name} has images absent from the source model: {sorted(missing)[:3]}")
            target = args.output / "subsets" / name
            manifest = target / "images.json"
            if manifest.is_file():
                if json.loads(manifest.read_text()) != chosen:
                    parser.error(f"{target} holds a different image set; choose a fresh --output")
                listing.append(subset)
                continue
            for folder in ("images", "gt_sparse", "depth"):
                (target / folder).mkdir(parents=True, exist_ok=True)
            for image in chosen:
                stem = Path(image).stem
                store = depth_store / f"{stem}.npy"
                if not store.is_file():
                    convert_depth(model / "depths" / f"{stem}.h5", store, args.max_depth_ratio)
                for link, source in ((target / "images" / image, (model / "images" / image).resolve()),
                                     (target / "depth" / f"{stem}.npy", store)):
                    if not link.is_symlink():
                        link.symlink_to(source)
            headers = [images[image][0] for image in chosen]
            used = sorted({header.split()[8] for header in headers}, key=int)
            (target / "gt_sparse/cameras.txt").write_text("".join(f"{cameras[c]}\n" for c in used))
            (target / "gt_sparse/images.txt").write_text("".join(f"{h}\n\n" for h in headers))
            (target / "gt_sparse/points3D.txt").write_text("")
            manifest.write_text(json.dumps(chosen) + "\n")
            listing.append(subset)
    (args.output / "subsets.json").write_text(json.dumps(listing, indent=1) + "\n")
    print(f"{len(listing)} sets in {args.output / 'subsets'}")


if __name__ == "__main__":
    main()
