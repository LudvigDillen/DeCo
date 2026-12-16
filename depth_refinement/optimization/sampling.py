"""Shared integer-pixel-center grids for depth refinement and EPO."""

import torch


def pixel_grid(height, width, *, device, dtype=torch.float32, stride=1, border=0):
    """Return [H_grid,W_grid,2] coordinates in (x,y) order, on the chosen device."""
    if stride < 1 or border < 0:
        raise ValueError("stride must be positive and border non-negative")
    rows, columns = torch.meshgrid(
        torch.arange(border, height - border, stride, device=device),
        torch.arange(border, width - border, stride, device=device),
        indexing="ij",
    )
    return torch.stack((columns, rows), dim=-1).to(dtype)
