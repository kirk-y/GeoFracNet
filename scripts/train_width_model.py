from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from train_global_field_model import Standardizer, split_by_case  # noqa: E402
from v4_physics.losses import tip_zero_loss  # noqa: E402
from v4_width.models import WidthFNOFiLM, WidthResUNetFiLM, WidthShapeScaleResUNetFiLM, WidthShapeScaleTaperResUNetFiLM, WidthShapeScaleGeomScaleResUNetFiLM, WidthUNOFiLM, WidthWaveletLiteFiLM, WidthLatentDeepONetFiLM  # noqa: E402


class WidthDataset(Dataset):
    def __init__(
        self,
        arrays: dict[str, np.ndarray],
        indices: np.ndarray,
        scaler: Standardizer,
        geometry_input_mode: str = "full",
    ):
        self.x_field = arrays["x_width_field"][indices].astype(np.float32)
        clusters = int(arrays["y_width"].shape[1])
        self.support_mask = self.x_field[:, clusters * 3:clusters * 4].copy()
        if geometry_input_mode == "none":
            self.x_field = self.x_field.copy()
            self.x_field[:, clusters * 3:clusters * 6] = 0.0
        elif geometry_input_mode != "full":
            raise ValueError(f"unsupported geometry_input_mode: {geometry_input_mode}")
        self.x_vec_raw = arrays["x_vec"][indices].astype(np.float32)
        self.x_vec = scaler.transform(self.x_vec_raw)
        self.y_mask = arrays["y_mask"][indices].astype(np.float32)
        self.y_width = arrays["y_width"][indices].astype(np.float32)
        if "physics_tip_mask" in arrays:
            self.physics_tip_mask = arrays["physics_tip_mask"][indices].astype(np.float32)
        else:
            self.physics_tip_mask = np.zeros_like(self.y_mask, dtype=np.float32)
        if "physics_final_fi" in arrays:
            self.physics_final_fi = arrays["physics_final_fi"][indices].astype(np.float32)
        else:
            self.physics_final_fi = np.zeros_like(self.y_mask, dtype=np.float32)
        if "physics_final_pf" in arrays:
            self.physics_final_pf = arrays["physics_final_pf"][indices].astype(np.float32)
        else:
            self.physics_final_pf = np.zeros_like(self.y_mask, dtype=np.float32)
        self.extra_physics = {}
        for key in ["physics_final_dnl", "physics_final_ct", "physics_final_pressure_total", "physics_final_source", "physics_ddm_matrix", "physics_ddm_col_index", "physics_ddm_col_mask", "physics_ddm_target_pressure", "physics_ddm_row_mask"]:
            if key in arrays:
                dtype = np.int64 if key == "physics_ddm_col_index" else np.float32
                self.extra_physics[key] = arrays[key][indices].astype(dtype)

    def __len__(self) -> int:
        return len(self.x_field)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        item = {
            "x_field": torch.from_numpy(self.x_field[idx]),
            "support_mask": torch.from_numpy(self.support_mask[idx]),
            "x_vec": torch.from_numpy(self.x_vec[idx]),
            "x_vec_raw": torch.from_numpy(self.x_vec_raw[idx]),
            "y_mask": torch.from_numpy(self.y_mask[idx]),
            "y_width": torch.from_numpy(self.y_width[idx]),
            "physics_tip_mask": torch.from_numpy(self.physics_tip_mask[idx]),
            "physics_final_fi": torch.from_numpy(self.physics_final_fi[idx]),
            "physics_final_pf": torch.from_numpy(self.physics_final_pf[idx]),
        }
        item.update({key: torch.from_numpy(value[idx]) for key, value in self.extra_physics.items()})
        return item



def apply_width_structure(pred_width: torch.Tensor, batch: dict[str, torch.Tensor], hard_support: bool) -> torch.Tensor:
    if not hard_support:
        return pred_width
    clusters = batch["y_width"].shape[1]
    # P3 GT-geometry layout: init mask/width/sdf, final mask, final sdf, boundary dist, valid, coords.
    final_mask = batch.get("support_mask")
    if final_mask is None:
        final_mask = batch["x_field"][:, clusters * 3:clusters * 4]
    return pred_width * (final_mask > 0.5).float()

def smoothness_loss(width: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    dx = torch.abs(width[..., :, 1:] - width[..., :, :-1]) * mask[..., :, 1:] * mask[..., :, :-1]
    dy = torch.abs(width[..., 1:, :] - width[..., :-1, :]) * mask[..., 1:, :] * mask[..., :-1, :]
    denom = dx.numel() + dy.numel()
    return (dx.sum() + dy.sum()) / max(float(denom), 1.0)


def profile_loss(pred_width: torch.Tensor, gt: torch.Tensor, mask: torch.Tensor, width_scale: float) -> torch.Tensor:
    zero = pred_width.mean() * 0.0
    losses = []
    denom_x = mask.sum(dim=2).clamp_min(1.0)
    valid_x = mask.sum(dim=2) > 0.5
    pred_x = (pred_width * mask).sum(dim=2) / denom_x
    gt_x = (gt * mask).sum(dim=2) / denom_x
    if valid_x.any():
        losses.append(F.smooth_l1_loss(pred_x[valid_x] / width_scale, gt_x[valid_x] / width_scale))
    denom_y = mask.sum(dim=3).clamp_min(1.0)
    valid_y = mask.sum(dim=3) > 0.5
    pred_y = (pred_width * mask).sum(dim=3) / denom_y
    gt_y = (gt * mask).sum(dim=3) / denom_y
    if valid_y.any():
        losses.append(F.smooth_l1_loss(pred_y[valid_y] / width_scale, gt_y[valid_y] / width_scale))
    return sum(losses) / len(losses) if losses else zero


def macro_head_loss(pred_aux: dict[str, torch.Tensor] | None, gt: torch.Tensor, mask: torch.Tensor, width_scale: float) -> torch.Tensor:
    zero = gt.mean() * 0.0
    if pred_aux is None or "macro" not in pred_aux:
        return zero
    active_count = mask.sum(dim=(2, 3))
    valid = active_count > 0.5
    gt_mean = (gt * mask).sum(dim=(2, 3)) / active_count.clamp_min(1.0)
    gt_max = torch.where(mask > 0.5, gt, torch.zeros_like(gt)).amax(dim=(2, 3))
    target = torch.stack([gt_mean, gt_max], dim=-1)
    if not valid.any():
        return zero
    return F.smooth_l1_loss(pred_aux["macro"][valid] / width_scale, target[valid] / width_scale)


def fi_region_weighted_loss(pred_width: torch.Tensor, batch: dict[str, torch.Tensor], width_scale: float, w_fi1: float, w_fi2: float, w_fi3: float) -> torch.Tensor:
    zero = pred_width.mean() * 0.0
    fi = batch.get("physics_final_fi")
    if fi is None:
        return zero
    gt = batch["y_width"]
    mask = batch["y_mask"] > 0.5
    if not mask.any():
        return zero
    weights = torch.zeros_like(gt)
    weights = torch.where(fi == 1, torch.full_like(weights, float(w_fi1)), weights)
    weights = torch.where(fi == 2, torch.full_like(weights, float(w_fi2)), weights)
    weights = torch.where(fi >= 3, torch.full_like(weights, float(w_fi3)), weights)
    weights = weights * mask.float()
    denom = weights.sum().clamp_min(1.0)
    point = F.smooth_l1_loss(pred_width / width_scale, gt / width_scale, reduction="none")
    return (point * weights).sum() / denom


def tip_mask_zero_loss(pred_width: torch.Tensor, batch: dict[str, torch.Tensor], width_scale: float) -> torch.Tensor:
    zero = pred_width.mean() * 0.0
    tip_mask = batch.get("physics_tip_mask")
    if tip_mask is None:
        return zero
    support = batch["y_mask"] > 0.5
    keep = (tip_mask > 0.5) & support
    if not keep.any():
        return zero
    interior = support & (tip_mask <= 0.5)
    if interior.any():
        scale = pred_width[interior].detach().mean().clamp_min(1.0e-5)
    else:
        scale = torch.as_tensor(float(width_scale), device=pred_width.device, dtype=pred_width.dtype).clamp_min(1.0e-5)
    normalized = pred_width[keep] / scale
    return F.smooth_l1_loss(normalized, torch.zeros_like(normalized))


def pressure_aux_loss(pred_aux: dict[str, torch.Tensor] | None, batch: dict[str, torch.Tensor], pressure_scale: float) -> torch.Tensor:
    gt = batch["y_width"]
    zero = gt.mean() * 0.0
    if pred_aux is None or "pressure" not in pred_aux:
        return zero
    target = batch.get("physics_final_pf")
    if target is None:
        return zero
    keep = (batch["y_mask"] > 0.5) & (batch.get("physics_final_fi", batch["y_mask"]) > 0.5)
    if not keep.any():
        return zero
    scale = torch.as_tensor(float(pressure_scale), device=target.device, dtype=target.dtype).clamp_min(1.0)
    pred_norm = torch.asinh(pred_aux["pressure"] / scale)
    target_norm = torch.asinh(target / scale)
    return F.smooth_l1_loss(pred_norm[keep], target_norm[keep])


def terminal_fvm_loss(pred_width: torch.Tensor, batch: dict[str, torch.Tensor], vector_idx: dict[str, int]) -> torch.Tensor:
    required = ["physics_final_fi", "physics_final_dnl", "physics_final_ct", "physics_final_pressure_total", "physics_final_source"]
    if any(key not in batch for key in required) or any(key not in vector_idx for key in ["fk", "Cl", "Q", "dt", "dd"]):
        return pred_width.mean() * 0.0
    fi = batch["physics_final_fi"]
    valid = fi > 0
    keep = fi == 3
    pressure = batch["physics_final_pressure_total"]
    flux = torch.zeros_like(pred_width)
    fk = batch["x_vec_raw"][:, vector_idx["fk"]].view(-1, 1, 1, 1).clamp_min(1.0e-12)
    dd = batch["x_vec_raw"][:, vector_idx["dd"]].view(-1, 1, 1, 1).clamp_min(1.0e-6)

    def shifted(x: torch.Tensor, dy: int, dx: int) -> torch.Tensor:
        padded = F.pad(x, (1, 1, 1, 1))
        y0, x0 = 1 + dy, 1 + dx
        return padded[..., y0:y0 + x.shape[-2], x0:x0 + x.shape[-1]]

    for dy, dx in [(0, -1), (0, 1), (-1, 0), (1, 0)]:
        neighbor_valid = shifted(valid.float(), dy, dx) > 0.5
        neighbor_width = shifted(pred_width, dy, dx)
        neighbor_pressure = shifted(pressure, dy, dx)
        coefficient = (0.5 * (pred_width + neighbor_width)).pow(3) / (dd.square() * 12.0 * fk)
        flux = flux + coefficient * (neighbor_pressure - pressure) * neighbor_valid.float()
    dt = batch["x_vec_raw"][:, vector_idx["dt"]].view(-1, 1, 1, 1)
    cl = batch["x_vec_raw"][:, vector_idx["Cl"]].view(-1, 1, 1, 1)
    leakoff = 2.0 * cl / torch.sqrt(batch["physics_final_ct"].clamp_min(1.0e-12))
    residual = pred_width - batch["physics_final_dnl"] - dt * flux - dt * batch["physics_final_source"] + dt * leakoff
    q = batch["x_vec_raw"][:, vector_idx["Q"]].abs().clamp_min(1.0e-12)
    scale = q * batch["x_vec_raw"][:, vector_idx["dt"]] / batch["x_vec_raw"][:, vector_idx["dd"]].square().clamp_min(1.0e-12)
    per_sample = (residual.square() * keep.float()).sum(dim=(1, 2, 3)).sqrt()
    per_sample = per_sample / (keep.sum(dim=(1, 2, 3)).float().sqrt().clamp_min(1.0) * scale)
    usable = keep.sum(dim=(1, 2, 3)) > 0
    return per_sample[usable].mean() if usable.any() else pred_width.mean() * 0.0


def terminal_ddm_loss(pred_width: torch.Tensor, batch: dict[str, torch.Tensor]) -> torch.Tensor:
    required = ["physics_ddm_matrix", "physics_ddm_col_index", "physics_ddm_col_mask", "physics_ddm_target_pressure", "physics_ddm_row_mask"]
    if any(key not in batch for key in required):
        return pred_width.mean() * 0.0
    flat = pred_width.flatten(1)
    width = torch.gather(flat, 1, batch["physics_ddm_col_index"].long()) * batch["physics_ddm_col_mask"]
    predicted_pressure = torch.bmm(batch["physics_ddm_matrix"], width.unsqueeze(-1)).squeeze(-1)
    residual = (predicted_pressure - batch["physics_ddm_target_pressure"]) * batch["physics_ddm_row_mask"]
    denom = torch.linalg.vector_norm(batch["physics_ddm_target_pressure"] * batch["physics_ddm_row_mask"], dim=1).clamp_min(1.0e-12)
    usable = batch["physics_ddm_row_mask"].sum(dim=1) > 0
    relative = torch.linalg.vector_norm(residual, dim=1) / denom
    return relative[usable].mean() if usable.any() else pred_width.mean() * 0.0


def geom_bin_loss(pred_width: torch.Tensor, batch: dict[str, torch.Tensor], width_scale: float, num_bins: int = 4) -> torch.Tensor:
    gt = batch["y_width"]
    mask = batch["y_mask"]
    clusters = gt.shape[1]
    boundary = torch.clamp(batch["x_field"][:, clusters * 5:clusters * 6], min=0.0) * mask
    flat = boundary.flatten(2)
    denom = flat.amax(dim=-1, keepdim=True).clamp_min(1.0e-6)
    boundary_norm = (flat / denom).view_as(boundary)
    losses = []
    for i in range(num_bins):
        lo = float(i) / float(num_bins)
        hi = float(i + 1) / float(num_bins)
        if i == num_bins - 1:
            keep = (boundary_norm >= lo) & (boundary_norm <= hi) & (mask > 0.5)
        else:
            keep = (boundary_norm >= lo) & (boundary_norm < hi) & (mask > 0.5)
        count = keep.sum(dim=(2, 3))
        valid = count > 0.5
        if not valid.any():
            continue
        keep_f = keep.float()
        pred_mean = (pred_width * keep_f).sum(dim=(2, 3)) / count.clamp_min(1.0)
        gt_mean = (gt * keep_f).sum(dim=(2, 3)) / count.clamp_min(1.0)
        losses.append(F.smooth_l1_loss(pred_mean[valid] / width_scale, gt_mean[valid] / width_scale))
    return sum(losses) / len(losses) if losses else pred_width.mean() * 0.0


def compute_loss(pred_width: torch.Tensor, batch: dict[str, torch.Tensor], width_scale: float, weights: dict[str, float], pred_aux: dict[str, torch.Tensor] | None = None) -> tuple[torch.Tensor, dict[str, float]]:
    mask = batch["y_mask"]
    gt = batch["y_width"]
    active = mask > 0.5
    pred_norm = pred_width / width_scale
    gt_norm = gt / width_scale
    zero = pred_width.mean() * 0.0
    if active.any():
        if weights.get("fi_width", 0.0) > 0.0:
            active_loss = fi_region_weighted_loss(
                pred_width,
                batch,
                width_scale,
                weights.get("fi1_weight", 1.0),
                weights.get("fi2_weight", 1.0),
                weights.get("fi3_weight", 1.0),
            )
        else:
            active_loss = F.smooth_l1_loss(pred_norm[active], gt_norm[active])
        log_loss = F.smooth_l1_loss(torch.log1p(pred_width[active] / 0.005), torch.log1p(gt[active] / 0.005))
    else:
        active_loss = zero
        log_loss = zero
    outside = (pred_width * (1.0 - mask)).mean() / width_scale
    smooth = smoothness_loss(pred_width / width_scale, mask)
    pred_sum = (pred_width * mask).sum(dim=(1, 2, 3))
    gt_sum = (gt * mask).sum(dim=(1, 2, 3)).clamp_min(1.0e-8)
    volume = torch.mean(torch.abs(pred_sum - gt_sum) / gt_sum)
    active_count = mask.sum(dim=(1, 2, 3)).clamp_min(1.0)
    pred_mean = pred_sum / active_count
    gt_mean = gt_sum / active_count
    wmean = torch.mean(torch.abs(pred_mean - gt_mean) / gt_mean.clamp_min(1.0e-8))
    cluster_active = mask.sum(dim=(2, 3)).clamp_min(1.0)
    gt_cluster_mean = (gt * mask).sum(dim=(2, 3)) / cluster_active
    if pred_aux is not None and "scale" in pred_aux and weights.get("scale_mean", 0.0) > 0.0:
        scale_mean = F.smooth_l1_loss(pred_aux["scale"] / width_scale, gt_cluster_mean / width_scale)
    else:
        scale_mean = zero
    prof = profile_loss(pred_width, gt, mask, width_scale) if weights.get("profile", 0.0) > 0.0 else zero
    macro = macro_head_loss(pred_aux, gt, mask, width_scale) if weights.get("macro", 0.0) > 0.0 else zero
    geom_bins = geom_bin_loss(pred_width, batch, width_scale) if weights.get("geom_bins", 0.0) > 0.0 else zero
    if weights.get("tip_zero", 0.0) > 0.0:
        clusters = gt.shape[1]
        geom_prob = torch.clamp(batch["x_field"][:, clusters * 3:clusters * 4], 0.0, 1.0)
        geom_sdf = batch["x_field"][:, clusters * 4:clusters * 5]
        tip_zero = tip_zero_loss(pred_width, geom_sdf, geom_prob)
    else:
        tip_zero = zero
    tip_mask_zero = tip_mask_zero_loss(pred_width, batch, width_scale) if weights.get("tip_mask_zero", 0.0) > 0.0 else zero
    pressure_aux = pressure_aux_loss(pred_aux, batch, weights.get("pressure_scale", 1000.0)) if weights.get("pressure_aux", 0.0) > 0.0 else zero
    fvm = terminal_fvm_loss(pred_width, batch, weights.get("vector_idx", {})) if weights.get("fvm", 0.0) > 0.0 else zero
    ddm = terminal_ddm_loss(pred_width, batch) if weights.get("ddm", 0.0) > 0.0 else zero
    loss = weights["active"] * active_loss + weights["log"] * log_loss + weights["outside"] * outside + weights["smooth"] * smooth + weights["volume"] * volume + weights["wmean"] * wmean + weights.get("scale_mean", 0.0) * scale_mean + weights.get("profile", 0.0) * prof + weights.get("macro", 0.0) * macro + weights.get("geom_bins", 0.0) * geom_bins + weights.get("tip_zero", 0.0) * tip_zero + weights.get("tip_mask_zero", 0.0) * tip_mask_zero + weights.get("pressure_aux", 0.0) * pressure_aux + weights.get("fvm", 0.0) * fvm + weights.get("ddm", 0.0) * ddm
    logs = {"loss": float(loss.detach()), "active": float(active_loss.detach()), "log": float(log_loss.detach()), "outside": float(outside.detach()), "smooth": float(smooth.detach()), "volume": float(volume.detach()), "wmean": float(wmean.detach()), "scale_mean": float(scale_mean.detach()), "profile": float(prof.detach()), "macro": float(macro.detach()), "geom_bins": float(geom_bins.detach()), "physics_tip_zero": float(tip_zero.detach()), "physics_tip_mask_zero": float(tip_mask_zero.detach()), "pressure_aux": float(pressure_aux.detach()), "physics_fvm": float(fvm.detach()), "physics_ddm": float(ddm.detach())}
    return loss, logs


@torch.no_grad()
def evaluate(model: torch.nn.Module, loader: DataLoader, device: torch.device, width_scale: float, vector_names: list[str]) -> dict[str, float]:
    model.eval()
    totals = {"active_mae": 0.0, "active_rmse": 0.0, "active_log_mae": 0.0, "outside_width": 0.0, "rel_volume_error": 0.0, "rel_wmean_error": 0.0, "rel_wmax_error": 0.0, "samples": 0.0}
    idx = {n: i for i, n in enumerate(vector_names)}
    by_n: dict[str, list[float]] = {}
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        pred = model(batch["x_field"], batch["x_vec"])["width"]
        pred = apply_width_structure(pred, batch, bool(getattr(model, "hard_support", False)))
        gt = batch["y_width"]
        mask = batch["y_mask"] > 0.5
        n = pred.shape[0]
        abs_errs = []
        rmses = []
        log_errs = []
        outside_vals = []
        vol_errs = []
        mean_errs = []
        max_errs = []
        for i in range(n):
            active = mask[i]
            if active.any():
                e = pred[i][active] - gt[i][active]
                mae = torch.mean(torch.abs(e))
                rmse = torch.sqrt(torch.mean(e * e))
                le = torch.mean(torch.abs(torch.log1p(pred[i][active] / 0.005) - torch.log1p(gt[i][active] / 0.005)))
                pv = torch.sum(pred[i][active])
                gv = torch.sum(gt[i][active]).clamp_min(1.0e-8)
                pm = torch.mean(pred[i][active])
                gm = torch.mean(gt[i][active]).clamp_min(1.0e-8)
                px = torch.max(pred[i][active])
                gx = torch.max(gt[i][active]).clamp_min(1.0e-8)
                vol = torch.abs(pv - gv) / gv
                wmean = torch.abs(pm - gm) / gm
                wmax = torch.abs(px - gx) / gx
            else:
                mae = rmse = le = vol = wmean = wmax = torch.tensor(0.0, device=device)
            outside = torch.mean(pred[i][~active]) if (~active).any() else torch.tensor(0.0, device=device)
            abs_errs.append(float(mae)); rmses.append(float(rmse)); log_errs.append(float(le)); outside_vals.append(float(outside)); vol_errs.append(float(vol)); mean_errs.append(float(wmean)); max_errs.append(float(wmax))
            if "Nclu" in idx:
                k = str(int(round(float(batch["x_vec_raw"][i, idx["Nclu"]].detach().cpu()))))
                by_n.setdefault(k, []).append(float(mae))
        totals["active_mae"] += float(np.mean(abs_errs)) * n
        totals["active_rmse"] += float(np.mean(rmses)) * n
        totals["active_log_mae"] += float(np.mean(log_errs)) * n
        totals["outside_width"] += float(np.mean(outside_vals)) * n
        totals["rel_volume_error"] += float(np.mean(vol_errs)) * n
        totals["rel_wmean_error"] += float(np.mean(mean_errs)) * n
        totals["rel_wmax_error"] += float(np.mean(max_errs)) * n
        totals["samples"] += n
    samples = max(totals.pop("samples"), 1.0)
    out = {k: v / samples for k, v in totals.items()}
    out["by_nclu_active_mae"] = {k: {"mean": float(np.mean(v)), "std": float(np.std(v)), "n": len(v)} for k, v in sorted(by_n.items())}
    return out


def split_high_q_low_fk_combination(
    arrays: dict[str, np.ndarray], split_seed: int, val_fraction: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, object]]:
    names = [str(name) for name in arrays["vector_names"]]
    q = arrays["x_vec"][:, names.index("Q")]
    fk = arrays["x_vec"][:, names.index("fk")]
    q_threshold = float(np.percentile(q, 60.0))
    fk_threshold = float(np.percentile(fk, 40.0))
    test_mask = (q >= q_threshold) & (fk <= fk_threshold)
    train_pool = np.where(~test_mask)[0]
    test_idx = np.where(test_mask)[0]
    rng = np.random.default_rng(split_seed)
    shuffled = train_pool.copy()
    rng.shuffle(shuffled)
    n_val = max(1, int(round(len(shuffled) * val_fraction)))
    val_idx = np.sort(shuffled[:n_val])
    train_idx = np.sort(shuffled[n_val:])
    metadata = {
        "mode": "high_q_low_fk_combination",
        "test_rule": "Q >= 60th percentile AND fk <= 40th percentile",
        "q_threshold": q_threshold,
        "fk_threshold": fk_threshold,
        "pool_high_q_not_low_fk": int(np.count_nonzero((q >= q_threshold) & (fk > fk_threshold))),
        "pool_low_fk_not_high_q": int(np.count_nonzero((q < q_threshold) & (fk <= fk_threshold))),
    }
    return train_idx, val_idx, test_idx, metadata


def proportional_allocation(total: int, capacities: dict[int, int]) -> dict[int, int]:
    capacity_total = sum(capacities.values())
    if total < 0 or total > capacity_total:
        raise ValueError(f"requested {total} samples from capacity {capacity_total}")
    exact = {key: total * value / max(capacity_total, 1) for key, value in capacities.items()}
    allocation = {key: min(capacities[key], int(np.floor(value))) for key, value in exact.items()}
    remaining = total - sum(allocation.values())
    order = sorted(capacities, key=lambda key: (exact[key] - allocation[key], capacities[key]), reverse=True)
    for key in order:
        if remaining <= 0:
            break
        if allocation[key] < capacities[key]:
            allocation[key] += 1
            remaining -= 1
    return allocation


def split_fixed_high_q_low_fk_fewshot(
    arrays: dict[str, np.ndarray],
    split_seed: int,
    val_fraction: float,
    fixed_test_count: int,
    fewshot_count: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, object]]:
    names = [str(name) for name in arrays["vector_names"]]
    x_vec = arrays["x_vec"].astype(np.float32)
    nclu = np.rint(x_vec[:, names.index("Nclu")]).astype(int)
    q = x_vec[:, names.index("Q")]
    fk = x_vec[:, names.index("fk")]
    q_threshold = float(np.percentile(q, 60.0))
    fk_threshold = float(np.percentile(fk, 40.0))
    ood_mask = (q >= q_threshold) & (fk <= fk_threshold)
    rng = np.random.default_rng(split_seed)
    by_nclu = {}
    for cluster in sorted(np.unique(nclu[ood_mask])):
        indices = np.where(ood_mask & (nclu == cluster))[0]
        rng.shuffle(indices)
        by_nclu[int(cluster)] = indices
    test_allocation = proportional_allocation(
        fixed_test_count, {key: len(value) for key, value in by_nclu.items()}
    )
    test_idx = np.sort(np.concatenate([
        by_nclu[key][:test_allocation[key]] for key in sorted(by_nclu)
    ]))
    adaptation_pool = {
        key: by_nclu[key][test_allocation[key]:] for key in sorted(by_nclu)
    }
    fewshot_allocation = proportional_allocation(
        fewshot_count, {key: len(value) for key, value in adaptation_pool.items()}
    )
    fewshot_idx = np.sort(np.concatenate([
        adaptation_pool[key][:fewshot_allocation[key]] for key in sorted(adaptation_pool)
    ])) if fewshot_count else np.asarray([], dtype=np.int64)
    non_ood_pool = np.where(~ood_mask)[0]
    rng.shuffle(non_ood_pool)
    n_val = max(1, int(round(len(non_ood_pool) * val_fraction)))
    val_idx = np.sort(non_ood_pool[:n_val])
    base_train_idx = np.sort(non_ood_pool[n_val:])
    train_idx = np.sort(np.concatenate([base_train_idx, fewshot_idx]))
    metadata = {
        "mode": "fixed_high_q_low_fk_fewshot",
        "test_rule": "fixed Q >= p60 AND fk <= p40 subset",
        "q_threshold": q_threshold,
        "fk_threshold": fk_threshold,
        "fixed_test_count": int(len(test_idx)),
        "fewshot_count": int(len(fewshot_idx)),
        "test_nclu_counts": {str(key): int(test_allocation[key]) for key in sorted(test_allocation)},
        "fewshot_nclu_counts": {str(key): int(fewshot_allocation[key]) for key in sorted(fewshot_allocation)},
    }
    return train_idx, val_idx, test_idx, metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Train V4-P3 geometry-conditioned width model.")
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--model", choices=["none", "concat", "film"], default="film")
    parser.add_argument("--architecture", choices=["direct", "fno", "uno", "wno_lite", "deeponet", "shapescale", "shapescale_taper", "shapescale_geomscale"], default="direct")
    parser.add_argument("--base-channels", type=int, default=24)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1.0e-3)
    parser.add_argument("--weight-decay", type=float, default=1.0e-4)
    parser.add_argument("--width-scale", type=float, default=0.05)
    parser.add_argument("--lambda-active", type=float, default=1.0)
    parser.add_argument("--lambda-log", type=float, default=0.5)
    parser.add_argument("--lambda-outside", type=float, default=0.1)
    parser.add_argument("--lambda-smooth", type=float, default=0.02)
    parser.add_argument("--hard-support", action="store_true", help="Force width output to zero outside the input final-geometry support.")
    parser.add_argument(
        "--geometry-input-mode",
        choices=["full", "none"],
        default="full",
        help="Use all geometry channels or zero terminal mask/SDF/distance channels.",
    )
    parser.add_argument("--lambda-volume", type=float, default=0.0)
    parser.add_argument("--lambda-wmean", type=float, default=0.0)
    parser.add_argument("--lambda-scale-mean", type=float, default=0.0, help="Supervise shapescale scale head with GT per-cluster mean width.")
    parser.add_argument("--lambda-profile", type=float, default=0.0, help="Supervise x/y projected width profiles inside each fracture support.")
    parser.add_argument("--lambda-macro", type=float, default=0.0, help="Supervise auxiliary mean/max width macro head when available.")
    parser.add_argument("--lambda-geom-bins", type=float, default=0.0, help="Supervise mean width in boundary-distance bins inside each fracture support.")
    parser.add_argument("--lambda-physics-tip-zero", type=float, default=0.0, help="Penalize nonzero width in a narrow band near the predicted fracture front.")
    parser.add_argument("--lambda-physics-tip-mask-zero", type=float, default=0.0, help="Penalize nonzero width on exported DDM-FVM tip-mask cells; training-only label, not a model input.")
    parser.add_argument("--fi-aware-width", action="store_true", help="Use exported FI labels to weight active width regression by region.")
    parser.add_argument("--lambda-pressure-aux", type=float, default=0.0, help="Supervise an auxiliary final pressure head from exported DDM-FVM pf labels; training-only label.")
    parser.add_argument("--lambda-physics-fvm", type=float, default=0.0, help="Penalize the terminal FI==3 FVM mass-balance residual using exported solver fields.")
    parser.add_argument("--lambda-physics-ddm", type=float, default=0.0, help="Penalize sampled terminal DDM elastic-equilibrium rows.")
    parser.add_argument("--physics-ddm-warmup-epochs", type=int, default=0, help="Keep the DDM loss disabled for this many initial epochs.")
    parser.add_argument("--physics-ddm-ramp-epochs", type=int, default=0, help="Linearly ramp the DDM loss to its target weight after warmup.")
    parser.add_argument("--pressure-scale", type=float, default=1000.0, help="Scale used before asinh normalization of pressure auxiliary targets.")
    parser.add_argument("--fi1-weight", type=float, default=2.0, help="Width-regression weight for FI=1 active front-buffer cells.")
    parser.add_argument("--fi2-weight", type=float, default=1.5, help="Width-regression weight for FI=2 boundary/front cells.")
    parser.add_argument("--fi3-weight", type=float, default=1.0, help="Width-regression weight for FI>=3 established interior cells.")
    parser.add_argument("--init-checkpoint", type=Path, default=None, help="Optional checkpoint used to initialize model weights before training.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--split-seed",
        type=int,
        default=None,
        help="Case split seed; defaults to --seed for backward compatibility.",
    )
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--test-fraction", type=float, default=0.15)
    parser.add_argument(
        "--split-mode",
        choices=["random", "high_q_low_fk_combination", "fixed_high_q_low_fk_fewshot"],
        default="random",
        help="Use the standard random split or a strict high-Q/low-fk combination holdout.",
    )
    parser.add_argument("--train-fraction", type=float, default=1.0, help="Deterministically subsample the train split; val/test remain fixed.")
    parser.add_argument("--train-subset-seed", type=int, default=None, help="Seed for train-fraction subsampling; defaults to split seed.")
    parser.add_argument("--ood-fixed-test-count", type=int, default=40)
    parser.add_argument("--ood-fewshot-count", type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed)
    arrays = dict(np.load(args.dataset_dir / "dataset.npz", allow_pickle=True))
    split_seed = args.seed if args.split_seed is None else args.split_seed
    if args.split_mode == "fixed_high_q_low_fk_fewshot":
        train_idx, val_idx, test_idx, split_metadata = split_fixed_high_q_low_fk_fewshot(
            arrays,
            split_seed,
            args.val_fraction,
            args.ood_fixed_test_count,
            args.ood_fewshot_count,
        )
    elif args.split_mode == "high_q_low_fk_combination":
        train_idx, val_idx, test_idx, split_metadata = split_high_q_low_fk_combination(
            arrays, split_seed, args.val_fraction
        )
    else:
        train_idx, val_idx, test_idx = split_by_case(
            arrays["case_id"], split_seed, args.val_fraction, args.test_fraction
        )
        split_metadata = {"mode": "random"}
    if args.train_fraction <= 0.0 or args.train_fraction > 1.0:
        raise ValueError("--train-fraction must be in (0, 1]")
    if args.train_fraction < 1.0:
        rng = np.random.default_rng(split_seed if args.train_subset_seed is None else args.train_subset_seed)
        shuffled = np.array(train_idx, copy=True)
        rng.shuffle(shuffled)
        keep = max(1, int(round(len(shuffled) * float(args.train_fraction))))
        train_idx = np.sort(shuffled[:keep])
    scaler = Standardizer().fit(arrays["x_vec"][train_idx].astype(np.float32))
    train_ds = WidthDataset(arrays, train_idx, scaler, args.geometry_input_mode)
    val_ds = WidthDataset(arrays, val_idx, scaler, args.geometry_input_mode)
    test_ds = WidthDataset(arrays, test_idx, scaler, args.geometry_input_mode)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)
    vector_names = [str(x) for x in arrays["vector_names"]]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.architecture == "shapescale":
        model_cls = WidthShapeScaleResUNetFiLM
    elif args.architecture == "shapescale_taper":
        model_cls = WidthShapeScaleTaperResUNetFiLM
    elif args.architecture == "shapescale_geomscale":
        model_cls = WidthShapeScaleGeomScaleResUNetFiLM
    elif args.architecture == "fno":
        model_cls = WidthFNOFiLM
    elif args.architecture == "uno":
        model_cls = WidthUNOFiLM
    elif args.architecture == "wno_lite":
        model_cls = WidthWaveletLiteFiLM
    elif args.architecture == "deeponet":
        model_cls = WidthLatentDeepONetFiLM
    else:
        model_cls = WidthResUNetFiLM
    model = model_cls(arrays["x_width_field"].shape[1], arrays["x_vec"].shape[1], arrays["y_width"].shape[1], args.base_channels, args.model, args.width_scale).to(device)
    model.hard_support = args.hard_support
    if args.init_checkpoint is not None:
        init_ckpt = torch.load(args.init_checkpoint, map_location=device, weights_only=False)
        model.load_state_dict(init_ckpt["model_state"], strict=False)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    weights = {"active": args.lambda_active, "log": args.lambda_log, "outside": args.lambda_outside, "smooth": args.lambda_smooth, "volume": args.lambda_volume, "wmean": args.lambda_wmean, "scale_mean": args.lambda_scale_mean, "profile": args.lambda_profile, "macro": args.lambda_macro, "geom_bins": args.lambda_geom_bins, "tip_zero": args.lambda_physics_tip_zero, "tip_mask_zero": args.lambda_physics_tip_mask_zero, "pressure_aux": args.lambda_pressure_aux, "pressure_scale": args.pressure_scale, "fvm": args.lambda_physics_fvm, "ddm": args.lambda_physics_ddm, "vector_idx": {name: i for i, name in enumerate(vector_names)}, "fi_width": 1.0 if args.fi_aware_width else 0.0, "fi1_weight": args.fi1_weight, "fi2_weight": args.fi2_weight, "fi3_weight": args.fi3_weight}
    args.out_dir.mkdir(parents=True, exist_ok=True)
    best = float("inf")
    best_path = args.out_dir / "model.pt"
    history = []
    for epoch in range(1, args.epochs + 1):
        if args.lambda_physics_ddm > 0.0 and epoch > args.physics_ddm_warmup_epochs:
            if args.physics_ddm_ramp_epochs > 0:
                ramp = min(1.0, float(epoch - args.physics_ddm_warmup_epochs) / float(args.physics_ddm_ramp_epochs))
            else:
                ramp = 1.0
            weights["ddm"] = args.lambda_physics_ddm * ramp
        else:
            weights["ddm"] = 0.0
        model.train(); acc={}; nb=0
        for batch in train_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            opt.zero_grad()
            pred_aux = model(batch["x_field"], batch["x_vec"])
            pred = apply_width_structure(pred_aux["width"], batch, args.hard_support)
            loss, logs = compute_loss(pred, batch, args.width_scale, weights, pred_aux)
            loss.backward(); opt.step()
            for k,v in logs.items(): acc[k]=acc.get(k,0.0)+v
            nb += 1
        train_logs = {k:v/max(nb,1) for k,v in acc.items()}
        val = evaluate(model, val_loader, device, args.width_scale, vector_names)
        row = {"epoch": epoch, "lambda_physics_ddm_effective": weights["ddm"], "train": train_logs, "val": val}
        history.append(row); print(json.dumps(row))
        if val["active_mae"] < best:
            best = val["active_mae"]
            torch.save({"model_state": model.state_dict(), "args": vars(args), "vector_mean": scaler.mean, "vector_std": scaler.std, "vector_names": vector_names}, best_path)
    if best_path.exists():
        ckpt = torch.load(best_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state"], strict=False)
    test = evaluate(model, test_loader, device, args.width_scale, vector_names)
    metrics = {
        "best_val_active_mae": best,
        "test": test,
        "num_train": len(train_idx),
        "num_val": len(val_idx),
        "num_test": len(test_idx),
        "seed": args.seed,
        "split_seed": split_seed,
        "split_metadata": split_metadata,
        "history": history[-5:],
    }
    (args.out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (args.out_dir / "history.jsonl").write_text("\n".join(json.dumps(x) for x in history)+"\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
