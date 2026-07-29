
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

from v4_field.models import get_global_model_class  # noqa: E402
from v4_physics.losses import eikonal_loss, mask_sdf_sign_loss, no_healing_loss  # noqa: E402


class Standardizer:
    def fit(self, x: np.ndarray):
        self.mean = x.mean(axis=0, keepdims=True).astype(np.float32)
        self.std = x.std(axis=0, keepdims=True).astype(np.float32)
        self.std[self.std < 1.0e-12] = 1.0
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        return ((x - self.mean) / self.std).astype(np.float32)


class FieldDataset(Dataset):
    def __init__(self, arrays: dict[str, np.ndarray], indices: np.ndarray, vec_scaler: Standardizer):
        self.x_field = arrays["x_field"][indices].astype(np.float32)
        self.x_vec_raw = arrays["x_vec"][indices].astype(np.float32)
        self.x_vec = vec_scaler.transform(self.x_vec_raw)
        self.y_mask = arrays["y_mask"][indices].astype(np.float32)
        self.y_sdf = arrays["y_sdf"][indices].astype(np.float32)
        self.y_width = arrays["y_width"][indices].astype(np.float32)
        self.case_id = arrays["case_id"][indices]

    def __len__(self) -> int:
        return len(self.x_field)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return {
            "x_field": torch.from_numpy(self.x_field[idx]),
            "x_vec": torch.from_numpy(self.x_vec[idx]),
            "x_vec_raw": torch.from_numpy(self.x_vec_raw[idx]),
            "y_mask": torch.from_numpy(self.y_mask[idx]),
            "y_sdf": torch.from_numpy(self.y_sdf[idx]),
            "y_width": torch.from_numpy(self.y_width[idx]),
        }


def split_by_case(case_ids: np.ndarray, seed: int, val_fraction: float, test_fraction: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    unique = sorted({str(x) for x in case_ids})
    rng = random.Random(seed)
    rng.shuffle(unique)
    n = len(unique)
    n_test = max(1, round(n * test_fraction)) if n >= 3 else 0
    n_val = max(1, round(n * val_fraction)) if n >= 3 else 0
    test = set(unique[:n_test])
    val = set(unique[n_test:n_test + n_val])
    train_idx, val_idx, test_idx = [], [], []
    for i, cid in enumerate(case_ids):
        cid = str(cid)
        if cid in test:
            test_idx.append(i)
        elif cid in val:
            val_idx.append(i)
        else:
            train_idx.append(i)
    return np.asarray(train_idx), np.asarray(val_idx), np.asarray(test_idx)


def split_from_manifest(case_ids: np.ndarray, manifest_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    split_names = ("train_case_ids", "val_case_ids", "test_case_ids")
    split_sets = {name: {str(x) for x in manifest.get(name, [])} for name in split_names}
    for left_index, left in enumerate(split_names):
        for right in split_names[left_index + 1:]:
            overlap = split_sets[left] & split_sets[right]
            if overlap:
                raise ValueError(f"split manifest overlap between {left} and {right}: {sorted(overlap)[:5]}")
    known = {str(x) for x in case_ids}
    requested = set().union(*split_sets.values())
    missing = requested - known
    if missing:
        raise ValueError(f"split manifest contains unknown case IDs: {sorted(missing)[:5]}")
    indices = []
    for name in split_names:
        indices.append(np.asarray([i for i, case_id in enumerate(case_ids) if str(case_id) in split_sets[name]], dtype=np.int64))
    return tuple(indices)


def dice_loss(logits: torch.Tensor, target: torch.Tensor, eps: float = 1.0e-6) -> torch.Tensor:
    prob = torch.sigmoid(logits)
    dims = tuple(range(1, prob.ndim))
    inter = (prob * target).sum(dim=dims)
    denom = prob.sum(dim=dims) + target.sum(dim=dims)
    return (1.0 - (2.0 * inter + eps) / (denom + eps)).mean()


def compute_loss(pred: dict[str, torch.Tensor], batch: dict[str, torch.Tensor], weights: dict[str, float], dd_idx: int | None, macro_idx: dict[str, int], raw_vec: torch.Tensor | None = None, pos_weight_cap: float = 20.0) -> tuple[torch.Tensor, dict[str, float]]:
    y_mask = batch["y_mask"]
    y_sdf = batch["y_sdf"]
    y_width = batch["y_width"]
    mask_logits = pred["mask_logits"]
    width = pred["width"]
    mask_prob = torch.sigmoid(mask_logits)
    pos = y_mask.sum().clamp_min(1.0)
    neg = (1.0 - y_mask).sum().clamp_min(1.0)
    pos_weight = torch.clamp(neg / pos, max=pos_weight_cap)
    bce = F.binary_cross_entropy_with_logits(mask_logits, y_mask, pos_weight=pos_weight)
    dice = dice_loss(mask_logits, y_mask)
    sdf = F.smooth_l1_loss(pred["sdf"], y_sdf)
    active = y_mask > 0.5
    if active.any():
        width_loss = F.smooth_l1_loss(width[active], y_width[active])
    else:
        width_loss = width.mean() * 0.0
    outside = (width * (1.0 - y_mask)).mean()
    sign = mask_sdf_sign_loss(mask_prob, pred["sdf"]) if weights.get("sign", 0.0) > 0.0 else width.mean() * 0.0
    eikonal = eikonal_loss(pred["sdf"], weights.get("sdf_clip", 64.0)) if weights.get("eikonal", 0.0) > 0.0 else width.mean() * 0.0
    init_mask = batch["x_field"][:, :y_mask.shape[1]]
    no_heal = no_healing_loss(init_mask, mask_prob) if weights.get("no_heal", 0.0) > 0.0 else width.mean() * 0.0
    macro_loss = width.mean() * 0.0
    if raw_vec is not None and dd_idx is not None and "macro_volume" in macro_idx and "macro_area" in macro_idx:
        dd = torch.clamp(raw_vec[:, dd_idx], min=1.0e-6)
        pred_area = mask_prob.sum(dim=(1, 2, 3)) * dd * dd
        pred_volume = (width * mask_prob).sum(dim=(1, 2, 3)) * dd * dd
        target_area = torch.clamp(raw_vec[:, macro_idx["macro_area"]], min=1.0e-6)
        target_volume = torch.clamp(raw_vec[:, macro_idx["macro_volume"]], min=1.0e-6)
        macro_loss = (torch.abs(pred_area - target_area) / target_area).mean() + (torch.abs(pred_volume - target_volume) / target_volume).mean()
    loss = bce + dice + weights["sdf"] * sdf + weights["width"] * width_loss + weights["outside"] * outside + weights["macro"] * macro_loss + weights.get("sign", 0.0) * sign + weights.get("eikonal", 0.0) * eikonal + weights.get("no_heal", 0.0) * no_heal
    logs = {"bce": float(bce.detach()), "dice_loss": float(dice.detach()), "sdf": float(sdf.detach()), "width": float(width_loss.detach()), "outside": float(outside.detach()), "macro": float(macro_loss.detach()), "physics_sign": float(sign.detach()), "physics_eikonal": float(eikonal.detach()), "physics_no_heal": float(no_heal.detach()), "loss": float(loss.detach())}
    return loss, logs


@torch.no_grad()
def evaluate(model: torch.nn.Module, loader: DataLoader, device: torch.device, threshold: float | None = 0.5) -> dict[str, float]:
    model.eval()
    thresholds = [float(threshold)] if threshold is not None else [round(x, 2) for x in np.linspace(0.05, 0.95, 19)]
    totals = {thr: {"iou": 0.0, "dice": 0.0, "samples": 0.0} for thr in thresholds}
    width_total = {"width_mae_active": 0.0, "outside_width": 0.0, "samples": 0.0}
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        pred = model(batch["x_field"], batch["x_vec"])
        prob = torch.sigmoid(pred["mask_logits"])
        ymask = batch["y_mask"] > 0.5
        n = batch["x_field"].shape[0]
        for thr in thresholds:
            pmask = prob > thr
            inter = (pmask & ymask).sum(dim=(1, 2, 3)).float()
            union = (pmask | ymask).sum(dim=(1, 2, 3)).float().clamp_min(1.0)
            denom = (pmask.sum(dim=(1, 2, 3)) + ymask.sum(dim=(1, 2, 3))).float().clamp_min(1.0)
            totals[thr]["iou"] += float((inter / union).mean()) * n
            totals[thr]["dice"] += float((2.0 * inter / denom).mean()) * n
            totals[thr]["samples"] += n
        active = ymask
        width_mae = torch.abs(pred["width"][active] - batch["y_width"][active]).mean() if active.any() else torch.tensor(0.0, device=device)
        outside = (pred["width"] * (~ymask).float()).mean()
        width_total["width_mae_active"] += float(width_mae) * n
        width_total["outside_width"] += float(outside) * n
        width_total["samples"] += n
    best_thr = thresholds[0]
    best_iou = -1.0
    result_by_thr = {}
    for thr, vals in totals.items():
        samples = max(vals["samples"], 1.0)
        row = {"iou": vals["iou"] / samples, "dice": vals["dice"] / samples}
        result_by_thr[str(thr)] = row
        if row["iou"] > best_iou:
            best_iou = row["iou"]
            best_thr = thr
    width_samples = max(width_total["samples"], 1.0)
    out = dict(result_by_thr[str(best_thr)])
    out["threshold"] = float(best_thr)
    out["width_mae_active"] = width_total["width_mae_active"] / width_samples
    out["outside_width"] = width_total["outside_width"] / width_samples
    if threshold is None:
        out["threshold_sweep"] = result_by_thr
    return out



def apply_condition_dropout(batch: dict[str, torch.Tensor], macro_idx: dict[str, int], dropout: float) -> dict[str, torch.Tensor]:
    if dropout <= 0.0:
        return batch
    b = batch["x_field"].shape[0]
    device = batch["x_field"].device
    keep = (torch.rand(b, device=device) >= dropout).float()
    if torch.all(keep > 0.5):
        return batch
    out = dict(batch)
    x_field = batch["x_field"].clone()
    clusters = batch["y_mask"].shape[1]
    # Channel layout with macro priors enabled: mask, width, sdf, valid, macro_envelope, macro_dist, coords.
    if x_field.shape[1] >= clusters * 6 + 2:
        prior_start = clusters * 4
        prior_end = clusters * 6
        x_field[:, prior_start:prior_end] *= keep[:, None, None, None]
    x_vec = batch["x_vec"].clone()
    if macro_idx:
        cols = torch.tensor(list(macro_idx.values()), dtype=torch.long, device=device)
        x_vec[:, cols] *= keep[:, None]
    out["x_field"] = x_field
    out["x_vec"] = x_vec
    return out

def main() -> None:
    parser = argparse.ArgumentParser(description="Train global Ta600 field model.")
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--model", choices=["none", "concat", "film"], default="film")
    parser.add_argument("--architecture", choices=["direct", "fno", "uno", "ufno", "deeponet"], default="direct")
    parser.add_argument("--attention", action="store_true")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1.0e-3)
    parser.add_argument("--weight-decay", type=float, default=1.0e-4)
    parser.add_argument("--base-channels", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--split-seed",
        type=int,
        default=None,
        help="Case-split seed; defaults to --seed for backward compatibility.",
    )
    parser.add_argument("--lambda-sdf", type=float, default=0.2)
    parser.add_argument("--lambda-width", type=float, default=1.0)
    parser.add_argument("--lambda-outside", type=float, default=0.05)
    parser.add_argument("--lambda-macro", type=float, default=0.0)
    parser.add_argument("--lambda-physics-sign", type=float, default=0.0)
    parser.add_argument("--lambda-physics-eikonal", type=float, default=0.0)
    parser.add_argument("--lambda-physics-no-heal", type=float, default=0.0)
    parser.add_argument("--sdf-clip", type=float, default=64.0)
    parser.add_argument("--pos-weight-cap", type=float, default=20.0)
    parser.add_argument("--macro-condition-dropout", type=float, default=0.0, help="Training-only probability of dropping macro prior channels and macro vector entries.")
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--test-fraction", type=float, default=0.15)
    parser.add_argument("--split-manifest", type=Path, default=None, help="Optional explicit train/val/test case-ID manifest.")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    arrays = dict(np.load(args.dataset_dir / "dataset.npz", allow_pickle=True))
    if args.split_manifest is not None:
        train_idx, val_idx, test_idx = split_from_manifest(arrays["case_id"], args.split_manifest)
    else:
        split_seed = args.seed if args.split_seed is None else args.split_seed
        train_idx, val_idx, test_idx = split_by_case(
            arrays["case_id"], split_seed, args.val_fraction, args.test_fraction
        )
    if len(train_idx) == 0:
        raise ValueError("empty train split")
    vec_scaler = Standardizer().fit(arrays["x_vec"][train_idx].astype(np.float32))
    train_ds = FieldDataset(arrays, train_idx, vec_scaler)
    val_ds = FieldDataset(arrays, val_idx if len(val_idx) else train_idx, vec_scaler)
    test_ds = FieldDataset(arrays, test_idx if len(test_idx) else val_idx if len(val_idx) else train_idx, vec_scaler)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)

    vector_names = [str(x) for x in arrays["vector_names"]]
    macro_idx = {name: vector_names.index(name) for name in vector_names if name.startswith("macro_")}
    dd_idx = vector_names.index("dd") if "dd" in vector_names else None
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_cls = get_global_model_class(args.architecture)
    model = model_cls(
        in_channels=arrays["x_field"].shape[1],
        vec_dim=arrays["x_vec"].shape[1],
        out_clusters=arrays["y_mask"].shape[1],
        base_channels=args.base_channels,
        conditioning=args.model,
        use_attention=args.attention,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    weights = {"sdf": args.lambda_sdf, "width": args.lambda_width, "outside": args.lambda_outside, "macro": args.lambda_macro, "sign": args.lambda_physics_sign, "eikonal": args.lambda_physics_eikonal, "no_heal": args.lambda_physics_no_heal, "sdf_clip": args.sdf_clip}
    args.out_dir.mkdir(parents=True, exist_ok=True)
    history = []
    best_val = -1.0
    best_path = args.out_dir / "model.pt"
    raw_x_vec = arrays["x_vec"].astype(np.float32)

    for epoch in range(1, args.epochs + 1):
        model.train()
        logs_acc: dict[str, float] = {}
        nb = 0
        for batch_id, batch in enumerate(train_loader):
            batch = {k: v.to(device) for k, v in batch.items()}
            opt.zero_grad()
            train_batch = apply_condition_dropout(batch, macro_idx, args.macro_condition_dropout)
            pred = model(train_batch["x_field"], train_batch["x_vec"])
            raw_vec_batch = train_batch.get("x_vec_raw")
            loss, logs = compute_loss(pred, batch, weights, dd_idx, macro_idx, raw_vec_batch, args.pos_weight_cap)
            loss.backward()
            opt.step()
            for k, v in logs.items():
                logs_acc[k] = logs_acc.get(k, 0.0) + v
            nb += 1
        train_logs = {k: v / max(nb, 1) for k, v in logs_acc.items()}
        val_metrics = evaluate(model, val_loader, device, threshold=None)
        row = {"epoch": epoch, "train": train_logs, "val": val_metrics}
        history.append(row)
        print(json.dumps(row))
        if val_metrics["iou"] > best_val:
            best_val = val_metrics["iou"]
            torch.save({"model_state": model.state_dict(), "args": vars(args), "vector_mean": vec_scaler.mean, "vector_std": vec_scaler.std, "vector_names": vector_names}, best_path)

    best_threshold = history[-1]["val"].get("threshold", 0.5) if history else 0.5
    # Use the best checkpoint selected by validation IoU and the best threshold from the final validation sweep.
    if best_path.exists():
        ckpt = torch.load(best_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state"])
    test_metrics = evaluate(model, test_loader, device, threshold=best_threshold)
    metrics = {
        "best_val_iou": best_val,
        "best_threshold": best_threshold,
        "architecture": args.architecture,
        "base_channels": args.base_channels,
        "trainable_parameters": int(sum(p.numel() for p in model.parameters() if p.requires_grad)),
        "test": test_metrics,
        "num_train": int(len(train_idx)),
        "num_val": int(len(val_idx)),
        "num_test": int(len(test_idx)),
        "history": history[-5:],
    }
    (args.out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (args.out_dir / "history.jsonl").write_text("\n".join(json.dumps(x) for x in history) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
