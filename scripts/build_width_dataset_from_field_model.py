from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from evaluate_global_field_model import FixedStandardizer, load_threshold  # noqa: E402
from train_global_field_model import FieldDataset, split_by_case  # noqa: E402
from v4_field.models import get_global_model_class  # noqa: E402


def predict_geometry(arrays: dict[str, np.ndarray], checkpoint: Path, batch_size: int, threshold: float, mask_mode: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
    ck_args = ckpt.get("args", {})
    scaler = FixedStandardizer(np.asarray(ckpt["vector_mean"]), np.asarray(ckpt["vector_std"]))
    model_arrays = arrays
    if ck_args.get("conditioning_transform") == "log_q_fk":
        model_arrays = dict(arrays)
        x_vec = arrays["x_vec"].astype(np.float32).copy()
        names = [str(name) for name in arrays["vector_names"]]
        for name in ("Q", "fk"):
            column = names.index(name)
            x_vec[:, column] = np.log(np.maximum(x_vec[:, column], 1.0e-12))
        model_arrays["x_vec"] = x_vec
    idx = np.arange(len(arrays["case_id"]), dtype=np.int64)
    ds = FieldDataset(model_arrays, idx, scaler)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False)
    architecture = ck_args.get("architecture")
    if architecture is None:
        state_keys = set(ckpt["model_state"])
        architecture = "fno" if any(key.startswith("blocks.0.spectral") for key in state_keys) else "direct"
    architecture = str(architecture)
    model_cls = get_global_model_class(architecture)
    model = model_cls(
        in_channels=arrays["x_field"].shape[1],
        vec_dim=arrays["x_vec"].shape[1],
        out_clusters=arrays["y_mask"].shape[1],
        base_channels=int(ck_args.get("base_channels", 16)),
        conditioning=str(ck_args.get("model", "film")),
        use_attention=bool(ck_args.get("attention", False)),
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    masks = []
    probs = []
    sdfs = []
    with torch.no_grad():
        for batch in loader:
            x_field = batch["x_field"].to(device)
            x_vec = batch["x_vec"].to(device)
            pred = model(x_field, x_vec)
            prob = torch.sigmoid(pred["mask_logits"])
            mask = prob if mask_mode == "prob" else (prob > threshold).float()
            probs.append(prob.cpu().numpy().astype(np.float32))
            masks.append(mask.cpu().numpy().astype(np.float32))
            sdfs.append(pred["sdf"].cpu().numpy().astype(np.float32))
    return np.concatenate(masks, axis=0), np.concatenate(sdfs, axis=0), np.concatenate(probs, axis=0)


def build_predgeo_width_dataset(args: argparse.Namespace) -> dict[str, np.ndarray]:
    arrays = dict(np.load(args.field_dataset / "dataset.npz", allow_pickle=True))
    if args.case_id_file is not None:
        selected = {line.strip() for line in args.case_id_file.read_text(encoding="utf-8").splitlines() if line.strip()}
        indices = np.asarray([i for i, case_id in enumerate(arrays["case_id"]) if str(case_id) in selected], dtype=np.int64)
        found = {str(arrays["case_id"][i]) for i in indices}
        missing = selected - found
        if missing:
            raise ValueError(f"case-ID file contains unknown cases: {sorted(missing)[:5]}")
        arrays = {key: value[indices] if isinstance(value, np.ndarray) and value.shape[:1] == (len(arrays["case_id"]),) else value for key, value in arrays.items()}
    pred_mask, pred_sdf, pred_prob = predict_geometry(arrays, args.checkpoint, args.batch_size, args.threshold, args.mask_mode)
    y_mask = arrays["y_mask"].astype(np.float32)
    y_width = np.nan_to_num(arrays["y_width"].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    if args.width_scale > 0:
        y_width = np.clip(y_width, 0.0, args.width_scale).astype(np.float32)
    x_field = arrays["x_field"].astype(np.float32)
    clusters = y_mask.shape[1]
    init_mask = x_field[:, :clusters]
    init_width = x_field[:, clusters:clusters * 2]
    init_sdf = x_field[:, clusters * 2:clusters * 3]
    valid = x_field[:, clusters * 3:clusters * 4]
    coords = x_field[:, -2:]
    boundary_dist = np.abs(pred_sdf).astype(np.float32)
    x_width_field = np.concatenate([
        init_mask,
        init_width,
        init_sdf,
        pred_mask.astype(np.float32),
        pred_sdf.astype(np.float32),
        boundary_dist,
        valid,
        coords,
    ], axis=1).astype(np.float32)
    active_gt = y_mask > 0.5
    pred_binary = pred_mask > 0.5 if args.mask_mode == "prob" else pred_mask > 0.5
    inter = np.logical_and(pred_binary, active_gt).sum(axis=(1, 2, 3)).astype(np.float32)
    union = np.logical_or(pred_binary, active_gt).sum(axis=(1, 2, 3)).astype(np.float32)
    denom = (pred_binary.sum(axis=(1, 2, 3)) + active_gt.sum(axis=(1, 2, 3))).astype(np.float32)
    iou = inter / np.maximum(union, 1.0)
    dice = 2.0 * inter / np.maximum(denom, 1.0)
    data = {
        "x_width_field": x_width_field,
        "x_vec": arrays["x_vec"].astype(np.float32),
        "y_mask": y_mask,
        "y_width": y_width,
        "case_id": arrays["case_id"],
        "sim_id": arrays["sim_id"],
        "vector_names": arrays["vector_names"],
        "pred_mask_prob": pred_prob.astype(np.float32),
        "meta_json": json.dumps({
            "source_field_dataset": str(args.field_dataset),
            "geometry_source": "p2_pred",
            "checkpoint": str(args.checkpoint),
            "threshold": args.threshold,
            "mask_mode": args.mask_mode,
            "width_scale": args.width_scale,
            "samples": int(y_mask.shape[0]),
            "mean_iou": float(iou.mean()),
            "mean_dice": float(dice.mean()),
        }, ensure_ascii=False),
    }
    for key, value in arrays.items():
        if key.startswith("physics_") and isinstance(value, np.ndarray) and value.shape[:1] == y_mask.shape[:1]:
            data[key] = value.astype(np.float32)
    return data


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a P3 width dataset using P2 predicted final geometry.")
    parser.add_argument("--field-dataset", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--metrics-json", type=Path, default=None)
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--mask-mode", choices=["binary", "prob"], default="binary")
    parser.add_argument("--width-scale", type=float, default=0.05)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--case-id-file", type=Path, default=None, help="Optional newline-delimited subset of case IDs.")
    args = parser.parse_args()
    threshold = args.threshold if args.threshold is not None else load_threshold(args.metrics_json)
    args.threshold = float(0.5 if threshold is None else threshold)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    data = build_predgeo_width_dataset(args)
    np.savez_compressed(args.out_dir / "dataset.npz", **data)
    meta = json.loads(data["meta_json"])
    active = data["y_mask"] > 0.5
    vals = data["y_width"][active]
    summary = {
        **meta,
        "x_width_field_shape": list(data["x_width_field"].shape),
        "x_vec_shape": list(data["x_vec"].shape),
        "y_width_shape": list(data["y_width"].shape),
        "active_width_percentiles": {str(q): float(np.percentile(vals, q)) if vals.size else 0.0 for q in [50, 90, 95, 99, 100]},
        "optional_physics_keys": sorted(k for k in data if k.startswith("physics_")),
        "vector_names": [str(x) for x in data["vector_names"]],
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
