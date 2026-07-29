#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from train_global_field_model import split_by_case  # noqa: E402
from v4_field.models import GlobalFNOFiLM, GlobalResUNetFiLM, GlobalUNOFiLM  # noqa: E402
from v4_width.models import (  # noqa: E402
    WidthFNOFiLM,
    WidthLatentDeepONetFiLM,
    WidthResUNetFiLM,
    WidthUNOFiLM,
    WidthWaveletLiteFiLM,
)


class OnlineDataset(Dataset):
    def __init__(self, arrays: dict[str, np.ndarray], indices: np.ndarray):
        self.x_field = arrays["x_field"][indices].astype(np.float32)
        self.x_vec = arrays["x_vec"][indices].astype(np.float32)
        self.y_mask = arrays["y_mask"][indices].astype(np.float32)
        self.y_width = arrays["y_width"][indices].astype(np.float32)
        self.case_id = arrays["case_id"][indices]

    def __len__(self) -> int:
        return len(self.x_field)

    def __getitem__(self, index: int) -> dict[str, object]:
        return {
            "x_field": torch.from_numpy(self.x_field[index]),
            "x_vec": torch.from_numpy(self.x_vec[index]),
            "y_mask": torch.from_numpy(self.y_mask[index]),
            "y_width": torch.from_numpy(self.y_width[index]),
            "case_id": str(self.case_id[index]),
        }


def field_model_class(name: str):
    return {"fno": GlobalFNOFiLM, "uno": GlobalUNOFiLM}.get(name, GlobalResUNetFiLM)


def width_model_class(name: str):
    return {
        "fno": WidthFNOFiLM,
        "uno": WidthUNOFiLM,
        "wno_lite": WidthWaveletLiteFiLM,
        "deeponet": WidthLatentDeepONetFiLM,
    }.get(name, WidthResUNetFiLM)


def boundary(mask: np.ndarray) -> np.ndarray:
    if not np.any(mask):
        return mask.astype(bool)
    return mask.astype(bool) & ~ndimage.binary_erosion(
        mask, structure=np.ones((3, 3, 3), dtype=bool), border_value=0
    )


def front_distances(pred: np.ndarray, gt: np.ndarray, spacing: float) -> tuple[float, float]:
    pred_edge = boundary(pred)
    gt_edge = boundary(gt)
    if not np.any(pred_edge) and not np.any(gt_edge):
        return 0.0, 0.0
    if not np.any(pred_edge) or not np.any(gt_edge):
        diagonal = spacing * float(np.sqrt(sum(size * size for size in gt.shape)))
        return diagonal, diagonal
    to_gt = ndimage.distance_transform_edt(~gt_edge, sampling=spacing)[pred_edge]
    to_pred = ndimage.distance_transform_edt(~pred_edge, sampling=spacing)[gt_edge]
    return max(float(to_gt.max()), float(to_pred.max())), 0.5 * (float(to_gt.mean()) + float(to_pred.mean()))


def mean_rows(rows: list[dict[str, object]]) -> dict[str, float]:
    ignored = {"case_id", "variant", "nclu"}
    return {
        key: float(np.mean([float(row[key]) for row in rows]))
        for key in rows[0]
        if key not in ignored
    }


def case_metrics(
    case_id: str,
    variant: str,
    nclu: int,
    probability: np.ndarray,
    support: np.ndarray,
    pred_width: np.ndarray,
    gt_mask: np.ndarray,
    gt_width: np.ndarray,
    spacing: float,
) -> dict[str, object]:
    pred_mask = support.astype(bool)
    gt_mask = gt_mask.astype(bool)
    union = pred_mask | gt_mask
    intersection = pred_mask & gt_mask
    pred_only = pred_mask & ~gt_mask
    active_error = pred_width[gt_mask] - gt_width[gt_mask]
    union_error = pred_width[union] - gt_width[union]
    hausdorff, chamfer = front_distances(pred_mask, gt_mask, spacing)
    pred_volume = float(pred_width.sum())
    gt_volume = float(gt_width[gt_mask].sum())
    pred_volume_active = float(pred_width[gt_mask].sum())
    pred_mean = float(pred_width[pred_mask].mean()) if np.any(pred_mask) else 0.0
    gt_mean = float(gt_width[gt_mask].mean()) if np.any(gt_mask) else 0.0
    pred_max = float(pred_width.max())
    gt_max = float(gt_width[gt_mask].max()) if np.any(gt_mask) else 0.0
    pred_mean_active = float(pred_width[gt_mask].mean()) if np.any(gt_mask) else 0.0
    pred_max_active = float(pred_width[gt_mask].max()) if np.any(gt_mask) else 0.0
    return {
        "case_id": case_id,
        "variant": variant,
        "nclu": nclu,
        "p2_iou": float(intersection.sum() / max(union.sum(), 1)),
        "p2_dice": float(2.0 * intersection.sum() / max(pred_mask.sum() + gt_mask.sum(), 1)),
        "front_hausdorff_m": hausdorff,
        "front_chamfer_m": chamfer,
        "active_mae_mm": float(np.mean(np.abs(active_error)) * 1000.0),
        "active_rmse_mm": float(np.sqrt(np.mean(active_error**2)) * 1000.0),
        "union_mae_mm": float(np.mean(np.abs(union_error)) * 1000.0),
        "outside_gt_width_mm": float(pred_width[~gt_mask].mean() * 1000.0),
        "false_positive_width_mm": float(pred_width[pred_only].mean() * 1000.0) if np.any(pred_only) else 0.0,
        "rel_volume_error_pct": 100.0 * abs(pred_volume - gt_volume) / max(gt_volume, 1.0e-12),
        "rel_volume_active_error_pct": 100.0 * abs(pred_volume_active - gt_volume) / max(gt_volume, 1.0e-12),
        "rel_wmean_error_pct": 100.0 * abs(pred_mean - gt_mean) / max(gt_mean, 1.0e-12),
        "rel_wmean_active_error_pct": 100.0 * abs(pred_mean_active - gt_mean) / max(gt_mean, 1.0e-12),
        "rel_wmax_error_pct": 100.0 * abs(pred_max - gt_max) / max(gt_max, 1.0e-12),
        "rel_wmax_active_error_pct": 100.0 * abs(pred_max_active - gt_max) / max(gt_max, 1.0e-12),
        "mean_probability": float(probability.mean()),
    }


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a frozen GeoFracNet terminal cascade.")
    parser.add_argument("--field-dataset", type=Path, required=True)
    parser.add_argument("--p2-checkpoint", type=Path, required=True)
    parser.add_argument("--p3-checkpoint", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--split", choices=["val", "test", "all"], default="test")
    parser.add_argument("--case-id-file", type=Path)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    arrays = dict(np.load(args.field_dataset / "dataset.npz", allow_pickle=True))
    p2_ckpt = torch.load(args.p2_checkpoint, map_location=device, weights_only=False)
    p3_ckpt = torch.load(args.p3_checkpoint, map_location=device, weights_only=False)
    p2_args = p2_ckpt.get("args", {})
    p3_args = p3_ckpt.get("args", {})
    split_seed = int(p3_args.get("split_seed", p3_args.get("seed", 40)))
    val_fraction = float(p3_args.get("val_fraction", 0.15))
    test_fraction = float(p3_args.get("test_fraction", 0.15))
    if args.case_id_file is not None:
        requested = {
            line.strip()
            for line in args.case_id_file.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        }
        available = np.asarray(arrays["case_id"]).astype(str)
        missing = sorted(requested - set(available))
        if missing:
            raise ValueError(f"case IDs are absent from the dataset: {missing}")
        indices = np.flatnonzero(np.isin(available, sorted(requested)))
        selection = "cases"
    elif args.split == "all":
        indices = np.arange(len(arrays["case_id"]), dtype=np.int64)
        selection = "all"
    else:
        _, val_indices, test_indices = split_by_case(arrays["case_id"], split_seed, val_fraction, test_fraction)
        indices = val_indices if args.split == "val" else test_indices
        selection = args.split
    if len(indices) == 0:
        raise ValueError("evaluation selection is empty")
    loader = DataLoader(OnlineDataset(arrays, indices), batch_size=args.batch_size, shuffle=False)

    clusters = arrays["y_mask"].shape[1]
    p2_cls = field_model_class(str(p2_args.get("architecture", "direct")))
    p2 = p2_cls(
        arrays["x_field"].shape[1],
        arrays["x_vec"].shape[1],
        clusters,
        int(p2_args.get("base_channels", 16)),
        str(p2_args.get("model", "film")),
        bool(p2_args.get("attention", False)),
    ).to(device)
    p2.load_state_dict(p2_ckpt["model_state"])
    p2.eval()

    p3_cls = width_model_class(str(p3_args.get("architecture", "direct")))
    p3 = p3_cls(
        7 * clusters + 2,
        arrays["x_vec"].shape[1],
        clusters,
        int(p3_args.get("base_channels", 16)),
        str(p3_args.get("model", "film")),
        float(p3_args.get("width_scale", 0.05)),
    ).to(device)
    p3.load_state_dict(p3_ckpt["model_state"], strict=False)
    p3.eval()

    p2_mean = torch.as_tensor(np.asarray(p2_ckpt["vector_mean"]), device=device)
    p2_std = torch.as_tensor(np.asarray(p2_ckpt["vector_std"]), device=device).clamp_min(1.0e-12)
    p3_mean = torch.as_tensor(np.asarray(p3_ckpt["vector_mean"]), device=device)
    p3_std = torch.as_tensor(np.asarray(p3_ckpt["vector_std"]), device=device).clamp_min(1.0e-12)
    vector_names = [str(name) for name in arrays["vector_names"]]
    nclu_col = vector_names.index("Nclu")
    dd_col = vector_names.index("dd")
    variants = {
        "prob_hard05": ("prob", 0.5),
        "prob_hard09": ("prob", 0.9),
        "binary05_hard05": ("binary05", 0.5),
        "binary09_hard09": ("binary09", 0.9),
    }
    rows: list[dict[str, object]] = []

    for batch in loader:
        x_field = batch["x_field"].to(device)
        x_vec_raw = batch["x_vec"].to(device)
        p2_out = p2(x_field, (x_vec_raw - p2_mean) / p2_std)
        probability = torch.sigmoid(p2_out["mask_logits"])
        sdf = p2_out["sdf"]
        for variant, (condition_mode, support_threshold) in variants.items():
            if condition_mode == "prob":
                final_condition = probability
            elif condition_mode == "binary05":
                final_condition = (probability > 0.5).float()
            else:
                final_condition = (probability > 0.9).float()
            support = probability > support_threshold
            p3_field = torch.cat(
                [
                    x_field[:, :clusters],
                    x_field[:, clusters : 2 * clusters],
                    x_field[:, 2 * clusters : 3 * clusters],
                    final_condition,
                    sdf,
                    torch.abs(sdf),
                    x_field[:, 3 * clusters : 4 * clusters],
                    x_field[:, -2:],
                ],
                dim=1,
            )
            pred_width = p3(p3_field, (x_vec_raw - p3_mean) / p3_std)["width"] * support.float()
            pred_np = pred_width.cpu().numpy()
            prob_np = probability.cpu().numpy()
            support_np = support.cpu().numpy()
            gt_mask_np = batch["y_mask"].numpy() > 0.5
            gt_width_np = batch["y_width"].numpy()
            x_vec_np = batch["x_vec"].numpy()
            for index in range(pred_np.shape[0]):
                rows.append(
                    case_metrics(
                        str(batch["case_id"][index]),
                        variant,
                        int(round(float(x_vec_np[index, nclu_col]))),
                        prob_np[index],
                        support_np[index],
                        pred_np[index],
                        gt_mask_np[index],
                        gt_width_np[index],
                        float(x_vec_np[index, dd_col]),
                    )
                )

    summaries: dict[str, object] = {}
    for variant in variants:
        variant_rows = [row for row in rows if row["variant"] == variant]
        by_nclu: dict[str, object] = {}
        grouped: dict[int, list[dict[str, object]]] = defaultdict(list)
        for row in variant_rows:
            grouped[int(row["nclu"])].append(row)
        for nclu, group in sorted(grouped.items()):
            by_nclu[str(nclu)] = {"n": len(group), **mean_rows(group)}
        summaries[variant] = {"n": len(variant_rows), **mean_rows(variant_rows), "by_nclu": by_nclu}

    args.out_dir.mkdir(parents=True, exist_ok=True)
    with (args.out_dir / f"per_case_{selection}.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    result = {
        "schema_version": 1,
        "field_dataset": str(args.field_dataset),
        "p2_checkpoint": str(args.p2_checkpoint),
        "p3_checkpoint": str(args.p3_checkpoint),
        "device": str(device),
        "selection": selection,
        "case_id_file": str(args.case_id_file) if args.case_id_file is not None else None,
        "split_seed": split_seed,
        "num_cases": len(indices),
        "variants": summaries,
    }
    (args.out_dir / f"summary_{selection}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
