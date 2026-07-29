from __future__ import annotations

import torch
import torch.nn.functional as F


def mask_sdf_sign_loss(mask_prob: torch.Tensor, sdf: torch.Tensor, temperature: float = 0.05) -> torch.Tensor:
    """Require the mask probability and normalized signed distance to share a front."""
    mask_from_sdf = torch.sigmoid(-sdf / max(float(temperature), 1.0e-6))
    return F.smooth_l1_loss(mask_from_sdf, mask_prob)


def eikonal_loss(sdf: torch.Tensor, sdf_clip_cells: float = 64.0, band: float = 0.25) -> torch.Tensor:
    """Eikonal residual for an SDF normalized by sdf_clip_cells."""
    dx = 0.5 * (sdf[..., 1:-1, 2:] - sdf[..., 1:-1, :-2])
    dy = 0.5 * (sdf[..., 2:, 1:-1] - sdf[..., :-2, 1:-1])
    grad = torch.sqrt(dx.square() + dy.square() + 1.0e-12)
    center = sdf[..., 1:-1, 1:-1]
    keep = torch.abs(center) < float(band)
    target = 1.0 / max(float(sdf_clip_cells), 1.0e-6)
    if not keep.any():
        return sdf.mean() * 0.0
    return F.smooth_l1_loss(grad[keep], torch.full_like(grad[keep], target))


def no_healing_loss(init_mask: torch.Tensor, final_mask_prob: torch.Tensor) -> torch.Tensor:
    denom = init_mask.sum().clamp_min(1.0)
    return (init_mask * (1.0 - final_mask_prob)).sum() / denom


def tip_zero_loss(width: torch.Tensor, sdf: torch.Tensor, mask_prob: torch.Tensor, band: float = 0.04) -> torch.Tensor:
    """Penalize width close to the predicted front, normalized by interior width."""
    keep = (sdf <= 0.0) & (sdf > -float(band)) & (mask_prob > 0.5)
    if not keep.any():
        return width.mean() * 0.0
    interior = (sdf <= -2.0 * float(band)) & (mask_prob > 0.5)
    scale = width[interior].mean().detach().clamp_min(1.0e-5) if interior.any() else width.mean().detach().clamp_min(1.0e-5)
    normalized = width[keep] / scale
    return F.smooth_l1_loss(normalized, torch.zeros_like(normalized))


def tip_taper_loss(
    width: torch.Tensor,
    sdf: torch.Tensor,
    mask_prob: torch.Tensor,
    near_band: float = 0.06,
    inner_start: float = 0.12,
    margin: float = 0.0,
) -> torch.Tensor:
    """Require mean near-front width not to exceed the inner-region mean."""
    near = (sdf <= 0.0) & (sdf > -float(near_band)) & (mask_prob > 0.5)
    inner = (sdf <= -float(inner_start)) & (mask_prob > 0.5)
    dims = tuple(range(2, width.ndim))
    near_count = near.sum(dim=dims)
    inner_count = inner.sum(dim=dims)
    valid = (near_count > 0) & (inner_count > 0)
    if not valid.any():
        return width.mean() * 0.0
    near_mean = (width * near).sum(dim=dims) / near_count.clamp_min(1)
    inner_mean = (width * inner).sum(dim=dims) / inner_count.clamp_min(1)
    scale = inner_mean.detach().clamp_min(1.0e-5)
    return (F.relu((near_mean - inner_mean) / scale + float(margin))[valid]).mean()
