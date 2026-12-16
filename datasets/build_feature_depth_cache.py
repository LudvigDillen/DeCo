#!/usr/bin/env python3
r"""Cache single-image depth and depth-head features of DA3-Mono, UniDepth v2 or MoGe-2.

The layout matches ``build_vggt_omega_cache.py --save_features``: ``depth_float/``
(float32 depth, 0 = invalid), ``mask/``, ``features/`` (float16 ``[C, h, w]``, the
input of the head's last layer, a 1x1 convolution) and ``head_proj.npz`` (that
layer's log-depth row). Each model's depth is linear in the features in log space:

    da3-mono     d = exp(W f + b)                      DPT head, 32 channels
    unidepth-v2  d = exp(W f + b) * ray_z              log radius (b includes UniDepth's +2)
    moge-2       d = s exp(W f + b) + t                log z before MoGe's shift; t in offset/

The features are stored on the grid on which the model resamples that layer's
output (DA3: its processing grid; UniDepth and MoGe-2: the image), so a bilinear
resampling of ``W f + b`` to the image reproduces the model's log-depth (exactly for
DA3 and MoGe-2; UniDepth resizes its 3D points instead, a negligible difference).
``meta.json`` records the median reconstruction error as a check.

Run one image per forward pass. Known focal lengths are given to the models that
accept them (UniDepth v2, MoGe-2), as for the MoGe-3 ETH3D cache.

See docs/reproduce-table4.md for dependencies and cache preparation.
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from build_moge_cache import get_image_files, horizontal_fov_degrees

_logger = logging.getLogger(__name__)
_REPO = Path(__file__).resolve().parents[1]
_DA3_SOURCE = _REPO / "third_party" / "epo" / "third_party" / "depth_anything_3" / "src"

MODELS = {
    "da3-mono": ("depth-anything/DA3MONO-LARGE", "f465978e618db8cc79c83b8bbf24964857db1875"),
    "unidepth-v2": ("lpiccinelli/unidepth-v2-vitl14", "52b349b514bd8b47642f67ac78cb7b5dc5c51dd9"),
    "moge-2": ("Ruicheng/moge-2-vitl", "39c4d5e957afe587e04eec59dc2bcc3be5ecd968"),
}


class LastLayerHook:
    """Keep the input and output of one module's latest call."""

    def __init__(self, module):
        self.inputs = self.output = None
        self.handle = module.register_forward_hook(self._store)

    def _store(self, module, inputs, output):
        self.inputs, self.output = inputs[0].detach().float(), output.detach().float()


def conv_row(conv, row=0):
    """Weight ``[1, C]`` and bias ``[1]`` of one output channel of a 1x1 convolution."""
    if conv.kernel_size != (1, 1):
        raise ValueError(f"Expected a 1x1 convolution, got kernel {conv.kernel_size}")
    weight = conv.weight.detach().float()[row:row + 1, :, 0, 0]
    return weight, conv.bias.detach().float()[row:row + 1]


def apply_row(features, weight, bias):
    """``W f + b`` for ``features [C, h, w]``; returns ``[h, w]``."""
    return torch.einsum("c,chw->hw", weight[0], features) + bias[0]


class Da3Mono:
    def __init__(self, snapshot):
        sys.path.insert(0, str(_DA3_SOURCE))
        from depth_anything_3.cfg import create_object, load_config
        from depth_anything_3.registry import MODEL_REGISTRY
        from depth_anything_3.utils.io.input_processor import InputProcessor
        from safetensors.torch import load_file

        self.net = create_object(load_config(MODEL_REGISTRY["da3mono-large"]))
        state = {k.removeprefix("model."): v for k, v in load_file(snapshot / "model.safetensors").items()}
        missing, unexpected = self.net.load_state_dict(state, strict=False)
        if missing or unexpected:
            raise RuntimeError(f"DA3 weights: missing {missing[:5]}, unexpected {unexpected[:5]}")
        self.net = self.net.cuda().eval()
        self.processor = InputProcessor()
        last = self.net.head.scratch.output_conv2[-1]
        self.hook = LastLayerHook(last)
        self.weight, self.bias = conv_row(last)
        if self.net.head.activation != "exp":
            raise RuntimeError(f"DA3 depth activation is {self.net.head.activation!r}, not exp")

    @torch.inference_mode()
    def __call__(self, rgb_path, image_size, focal):
        height, width = image_size
        x, _, _ = self.processor([str(rgb_path)], None, None, 504, "upper_bound_resize",
                                 num_workers=1, sequential=True, desc=None)
        x = x.cuda()
        if x.ndim == 4:
            x = x[None]  # [B=1, N=1, 3, h, w]
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        with torch.autocast(device_type="cuda", dtype=dtype):
            output = self.net(x, None, None, [], False)
        features = self.hook.inputs[0]  # [32, h, w] on the processing grid
        log_depth = apply_row(features, self.weight.cuda(), self.bias.cuda())
        network_depth = output["depth"].reshape(log_depth.shape).float()
        check = (log_depth - network_depth.log()).abs().median()
        # Resample log-depth to the image, so depth stays exp of a linear map of the features.
        depth = F.interpolate(log_depth[None, None], (height, width), mode="bilinear",
                              align_corners=False)[0, 0].exp()
        return dict(depth=depth, mask=torch.isfinite(depth) & (depth > 0), features=features,
                    offset=None, check=float(check))


class UniDepthV2Model:
    def __init__(self, snapshot):
        from unidepth.models import UniDepthV2
        from unidepth.utils.camera import Pinhole

        self.Pinhole = Pinhole
        self.model = UniDepthV2.from_pretrained(str(snapshot)).cuda().eval()
        self.model.interpolation_mode = "bilinear"
        last = self.model.pixel_decoder.depth_layer.to_depth_hr[-1]
        self.hook = LastLayerHook(last)
        self.weight, bias = conv_row(last)
        self.bias = bias + 2.0  # radius = exp(logits + 2), decoder.py

    @torch.inference_mode()
    def __call__(self, rgb_path, image_size, focal):
        height, width = image_size
        rgb = torch.from_numpy(np.array(Image.open(rgb_path).convert("RGB"))).permute(2, 0, 1)
        camera = None
        if focal is not None:
            fx, fy, cx, cy = focal
            K = torch.tensor([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=torch.float32)
            camera = self.Pinhole(K=K[None])
        output = self.model.infer(rgb.cuda(), camera)
        if not 0.5 <= width / height <= 2.5:
            raise ValueError("UniDepth would pad this image; padding is not handled")
        features = F.interpolate(self.hook.inputs, (height, width), mode="bilinear",
                                 align_corners=False)[0]  # [32, H, W], as UniDepth resizes points
        depth = output["depth"][0, 0].float()
        log_radius = apply_row(features, self.weight.cuda(), self.bias.cuda())
        ray_z = output["rays"][0, 2].float()
        mask = torch.isfinite(depth) & (depth > 0)
        check = (log_radius + ray_z.log() - depth.log())[mask].abs().median()
        return dict(depth=depth, mask=mask, features=features, offset=None, check=float(check))


class MoGe2:
    def __init__(self, snapshot, resolution_level=9):
        from moge.model.v2 import MoGeModel

        self.model = MoGeModel.from_pretrained(snapshot / "model.pt").cuda().eval()
        if self.model.remap_output != "exp":
            raise RuntimeError(f"MoGe-2 remap_output is {self.model.remap_output!r}, not exp")
        last = self.model.points_head.output_blocks[-1]
        self.hook = LastLayerHook(last)
        self.scale_hook = LastLayerHook(self.model.scale_head)
        self.weight, self.bias = conv_row(last, row=2)  # z channel
        self.resolution_level = resolution_level

    @torch.inference_mode()
    def __call__(self, rgb_path, image_size, focal):
        height, width = image_size
        image = torch.from_numpy(np.array(Image.open(rgb_path).convert("RGB")))
        image = image.permute(2, 0, 1).float().div(255).cuda()
        fov_x = None if focal is None else horizontal_fov_degrees(width, focal[0])
        output = self.model.infer(image, fov_x=fov_x, resolution_level=self.resolution_level,
                                  use_fp16=True)
        # MoGe resizes the head output to the image without antialiasing, then exponentiates z.
        features = F.interpolate(self.hook.inputs, (height, width), mode="bilinear",
                                 align_corners=False, antialias=False)[0]  # [32, H, W]
        scale = self.scale_hook.output.reshape(-1)[0].exp()
        r = scale * apply_row(features, self.weight.cuda(), self.bias.cuda()).exp()
        depth = output["depth"].float()
        mask = output["mask"].bool() & torch.isfinite(depth) & (depth > 0)
        gap = (depth - r)[mask]  # s * shift at every valid pixel
        offset = gap.median()
        check = ((gap - offset).abs() / depth[mask]).median()
        return dict(depth=depth, mask=mask, features=features, offset=float(offset),
                    check=float(check))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("rgb_files", type=str, help="Glob pattern for RGB files")
    parser.add_argument("output_dir", type=Path, help="Cache directory")
    parser.add_argument("--model", choices=tuple(MODELS), required=True)
    parser.add_argument("--snapshot", type=Path, default=None,
                        help="Local Hugging Face snapshot; default: use the pinned revision.")
    parser.add_argument("--intrinsics_dir", type=Path, default=None,
                        help="Per-image [fx, fy, cx, cy] .npy files, given to UniDepth v2 and MoGe-2.")
    parser.add_argument("--overwrite", action="store_true")
    options = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    repo, revision = MODELS[options.model]
    snapshot = options.snapshot
    if snapshot is None:
        from huggingface_hub import snapshot_download
        snapshot = Path(snapshot_download(repo, revision=revision))
    load_start = time.time()
    model = {"da3-mono": Da3Mono, "unidepth-v2": UniDepthV2Model, "moge-2": MoGe2}[options.model](snapshot)
    load_seconds = time.time() - load_start

    directories = {name: options.output_dir / name
                   for name in ("depth_float", "mask", "features", "offset")}
    for name, directory in directories.items():
        if name != "offset" or options.model == "moge-2":
            directory.mkdir(parents=True, exist_ok=True)
    np.savez(options.output_dir / "head_proj.npz", weight=model.weight.cpu().numpy(),
             bias=model.bias.cpu().numpy())

    files = get_image_files(options.rgb_files)
    checks, seconds, shapes = {}, [], set()
    for position, rgb_file in enumerate(files):
        stem = rgb_file.stem
        targets = [directories[n] / f"{stem}.{e}" for n, e in
                   (("depth_float", "npy"), ("mask", "png"), ("features", "npy"))]
        if options.model == "moge-2":
            targets.append(directories["offset"] / f"{stem}.npy")
        if all(p.exists() for p in targets) and not options.overwrite:
            continue
        with Image.open(rgb_file) as image:
            width, height = image.size
        focal = None
        if options.intrinsics_dir is not None and options.model != "da3-mono":
            values = np.load(options.intrinsics_dir / f"{stem}.npy")
            focal = tuple(map(float, values)) if values.shape == (4,) else (
                float(values[0, 0]), float(values[1, 1]), float(values[0, 2]), float(values[1, 2]))

        torch.cuda.synchronize()
        start = time.time()
        result = model(rgb_file, (height, width), focal)
        torch.cuda.synchronize()
        seconds.append(time.time() - start)

        depth = torch.where(result["mask"], result["depth"], torch.zeros_like(result["depth"]))
        np.save(targets[0], depth.cpu().numpy().astype(np.float32))
        Image.fromarray(result["mask"].cpu().numpy().astype(np.uint8) * 255).save(targets[1])
        np.save(targets[2], result["features"].half().cpu().numpy())
        if result["offset"] is not None:
            np.save(targets[3], np.float64(result["offset"]))
        checks[stem] = result["check"]
        shapes.add(tuple(result["features"].shape))
        if (position + 1) % 10 == 0 or position + 1 == len(files):
            _logger.info(f"{position + 1}/{len(files)}  {np.mean(seconds):.2f}s/img  "
                         f"check median {np.median(list(checks.values())):.2e}")

    meta_path = options.output_dir / "meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    meta.update({
        "model": options.model,
        "repo": repo,
        "snapshot_revision": revision if options.snapshot is None else None,
        "snapshot": str(snapshot),
        "views_per_forward_pass": 1,
        "rgb_files": options.rgb_files,
        "image_count": len(files),
        "intrinsics_dir": str(options.intrinsics_dir) if options.intrinsics_dir else None,
        "focal_given_to_model": options.intrinsics_dir is not None and options.model != "da3-mono",
        "feature_units": "float16 [C, h, w] input of the depth head's last 1x1 convolution",
        "feature_shapes": sorted(shapes) or meta.get("feature_shapes"),
        "depth_model": {
            "da3-mono": "d = exp(W f + b), resampled to the image in log space",
            "unidepth-v2": "d = exp(W f + b) * ray_z (b includes +2)",
            "moge-2": "d = s exp(W f + b) + t, t = offset/<stem>.npy",
        }[options.model],
        "float_depth_units": "float32 depth in depth_float/*.npy, 0 = invalid",
        "depth_convention": "camera-space z-depth",
        "reconstruction_check": {
            "da3-mono": "median |W f + b - log d_network| on the processing grid",
            "unidepth-v2": "median |W f + b + log ray_z - log d| over valid pixels",
            "moge-2": "median |d - s exp(W f + b) - t| / d over valid pixels",
        }[options.model],
        "reconstruction_check_per_image": {**meta.get("reconstruction_check_per_image", {}), **checks},
        "load_seconds": load_seconds,
        "seconds_per_image_mean": float(np.mean(seconds)) if seconds else None,
    })
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    _logger.info(f"Done: {len(seconds)} images → {options.output_dir}")


if __name__ == "__main__":
    main()
