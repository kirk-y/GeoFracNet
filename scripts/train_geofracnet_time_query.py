#!/usr/bin/env python3
"""Train and evaluate the time-query GeoFracNet cascade.

The script deliberately keeps the two deployable stages explicit:
FracGeometryNet predicts mask/SDF fields and FracWidthNet receives only the
predicted geometry at evaluation time.  A fixed absolute-time encoding is used
instead of the dataset terminal time (Ta), which would make long-horizon
evaluation an input-distribution test rather than a temporal extrapolation.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from train_width_model import compute_loss as production_width_loss  # noqa: E402
from v4_field.models import GlobalFNOFiLM, GlobalResUNetFiLM  # noqa: E402
from v4_width.models import WidthFNOFiLM, WidthResUNetFiLM  # noqa: E402


TIME_RAW_NAMES = {"Ta", "t", "tau", "sqrt_t", "log1p_t", "injected_volume"}
STATIC_KEEP_NAMES = {"E_plane_strain", "E", "PR", "Kic", "Nclu", "Dclu", "fk", "Cl", "Q", "dt", "dd", "q_per_cluster"}


def split_by_case(case_ids: np.ndarray, seed: int, val_fraction: float, test_fraction: float):
    cases = sorted({str(x) for x in case_ids})
    random.Random(seed).shuffle(cases)
    n_test = max(1, round(len(cases) * test_fraction)) if len(cases) >= 3 else 0
    n_val = max(1, round(len(cases) * val_fraction)) if len(cases) >= 3 else 0
    test_cases = set(cases[:n_test])
    val_cases = set(cases[n_test:n_test + n_val])
    train_cases = set(cases[n_test + n_val:])
    return tuple(np.asarray([i for i, c in enumerate(case_ids) if str(c) in group], dtype=np.int64)
                 for group in (train_cases, val_cases, test_cases))


def latest_indices(indices: np.ndarray, case_ids: np.ndarray, times: np.ndarray) -> np.ndarray:
    selected = []
    for case_id in np.unique(case_ids[indices]):
        group = indices[case_ids[indices] == case_id]
        selected.append(int(group[np.argmax(times[group])]))
    return np.asarray(selected, dtype=np.int64)


def time_mask(times: np.ndarray, excluded: set[float]) -> np.ndarray:
    result = np.zeros(times.shape, dtype=bool)
    for value in excluded:
        result |= np.isclose(times.astype(float), float(value), atol=1.0e-4)
    return result


class TimeEncoder:
    """Frozen static-parameter standardization and bounded physical time features."""

    def __init__(self, names: list[str], scale_s: float = 1800.0):
        self.names = names
        self.scale_s = float(scale_s)
        self.static_positions = [i for i, name in enumerate(names) if name in STATIC_KEEP_NAMES]
        self.static_names = [names[i] for i in self.static_positions]
        self.mean: np.ndarray | None = None
        self.std: np.ndarray | None = None

    def fit(self, raw: np.ndarray) -> "TimeEncoder":
        values = raw[:, self.static_positions].astype(np.float32)
        self.mean = values.mean(axis=0)
        self.std = values.std(axis=0)
        self.std = np.where(self.std < 1.0e-8, 1.0, self.std).astype(np.float32)
        return self

    def transform(self, raw: np.ndarray, times: np.ndarray) -> np.ndarray:
        if self.mean is None or self.std is None:
            raise RuntimeError("TimeEncoder must be fitted before transform")
        static = (raw[:, self.static_positions].astype(np.float32) - self.mean) / self.std
        tau = np.clip(times.astype(np.float32) / self.scale_s, 0.0, 2.0)
        time_features = np.stack([
            tau,
            np.sqrt(np.clip(tau, 0.0, None)),
            np.log1p(np.clip(times.astype(np.float32), 0.0, None)) / np.log1p(self.scale_s),
        ], axis=1).astype(np.float32)
        return np.concatenate([static, time_features], axis=1)

    @property
    def output_names(self) -> list[str]:
        return [*self.static_names, "tau_abs", "sqrt_tau_abs", "log1p_t_abs"]


class QueryDataset(Dataset):
    def __init__(self, arrays: dict[str, np.ndarray], indices: np.ndarray, vectors: np.ndarray):
        self.arrays = arrays
        self.indices = np.asarray(indices, dtype=np.int64)
        self.vectors = vectors

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, position: int) -> dict[str, torch.Tensor]:
        i = int(self.indices[position])
        return {
            "x_field": torch.from_numpy(self.arrays["x_field"][i]),
            "x_vec": torch.from_numpy(self.vectors[i]),
            "y_mask": torch.from_numpy(self.arrays["y_mask"][i]),
            "y_sdf": torch.from_numpy(self.arrays["y_sdf"][i]),
            "y_width": torch.from_numpy(self.arrays["y_width"][i]),
        }


def load_arrays(path: Path) -> dict[str, np.ndarray]:
    required = ["x_field", "x_vec", "y_mask", "y_sdf", "y_width", "case_id", "time", "vector_names"]
    with np.load(path / "dataset.npz", allow_pickle=True) as archive:
        return {key: archive[key] for key in required}


def make_geometry(args: argparse.Namespace, in_channels: int, vec_dim: int, clusters: int, device: torch.device):
    cls = GlobalFNOFiLM if args.backbone == "fno" else GlobalResUNetFiLM
    return cls(
        in_channels=in_channels,
        vec_dim=vec_dim,
        out_clusters=clusters,
        base_channels=args.geometry_channels,
        conditioning="film",
        use_attention=False,
    ).to(device)


def make_width(args: argparse.Namespace, in_channels: int, vec_dim: int, clusters: int, device: torch.device):
    cls = WidthFNOFiLM if args.backbone == "fno" else WidthResUNetFiLM
    return cls(
        in_channels=in_channels,
        vec_dim=vec_dim,
        out_clusters=clusters,
        base_channels=args.width_channels,
        conditioning="film",
        width_scale=args.width_scale,
        use_attention=False,
    ).to(device)


def dice_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    prob = torch.sigmoid(logits)
    dims = tuple(range(1, prob.ndim))
    inter = (prob * target).sum(dim=dims)
    denom = prob.sum(dim=dims) + target.sum(dim=dims)
    return (1.0 - (2.0 * inter + 1.0e-6) / (denom + 1.0e-6)).mean()


def geometry_loss(pred: dict[str, torch.Tensor], batch: dict[str, torch.Tensor]) -> torch.Tensor:
    y_mask = batch["y_mask"]
    y_sdf = batch["y_sdf"]
    pos = y_mask.sum().clamp_min(1.0)
    neg = (1.0 - y_mask).sum().clamp_min(1.0)
    pos_weight = (neg / pos).clamp(max=20.0)
    bce = F.binary_cross_entropy_with_logits(pred["mask_logits"], y_mask, pos_weight=pos_weight)
    dice = dice_loss(pred["mask_logits"], y_mask)
    sdf = F.smooth_l1_loss(pred["sdf"], y_sdf)
    return bce + dice + 0.2 * sdf


def geometry_metrics(pred: dict[str, torch.Tensor], batch: dict[str, torch.Tensor]) -> dict[str, float]:
    pmask = torch.sigmoid(pred["mask_logits"]) > 0.5
    ymask = batch["y_mask"] > 0.5
    inter = (pmask & ymask).sum(dim=(1, 2, 3)).float()
    union = (pmask | ymask).sum(dim=(1, 2, 3)).float().clamp_min(1.0)
    denom = (pmask.sum(dim=(1, 2, 3)) + ymask.sum(dim=(1, 2, 3))).float().clamp_min(1.0)
    return {
        "iou": float((inter / union).mean()),
        "dice": float((2.0 * inter / denom).mean()),
        "sdf_mae": float(torch.abs(pred["sdf"] - batch["y_sdf"]).mean()),
    }


@torch.no_grad()
def evaluate_geometry(model: torch.nn.Module, loader: DataLoader, device: torch.device) -> dict[str, float]:
    model.eval()
    sums = {"iou": 0.0, "dice": 0.0, "sdf_mae": 0.0, "samples": 0}
    for batch in loader:
        batch = {key: value.to(device) for key, value in batch.items()}
        metrics = geometry_metrics(model(batch["x_field"], batch["x_vec"]), batch)
        n = int(batch["x_field"].shape[0])
        for key in ("iou", "dice", "sdf_mae"):
            sums[key] += metrics[key] * n
        sums["samples"] += n
    n = max(sums["samples"], 1)
    return {key: sums[key] / n for key in ("iou", "dice", "sdf_mae")}


def train_geometry(args, arrays, vectors, train_idx, val_idx, device, init_path: Path | None):
    clusters = arrays["y_mask"].shape[1]
    model = make_geometry(args, arrays["x_field"].shape[1], vectors.shape[1], clusters, device)
    init_info = None
    if init_path is not None:
        checkpoint = torch.load(init_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model_state"], strict=True)
        init_info = str(init_path)
    train_loader = DataLoader(QueryDataset(arrays, train_idx, vectors), batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(QueryDataset(arrays, val_idx, vectors), batch_size=args.batch_size, shuffle=False, num_workers=0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    best_iou = -float("inf")
    best_epoch = 0
    wait = 0
    history = []
    optimizer_updates = 0
    args.geometry_dir.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, args.geometry_epochs + 1):
        model.train()
        loss_total = 0.0
        for batch in train_loader:
            if args.geometry_max_updates is not None and optimizer_updates >= args.geometry_max_updates:
                break
            batch = {key: value.to(device) for key, value in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            loss = geometry_loss(model(batch["x_field"], batch["x_vec"]), batch)
            loss.backward()
            optimizer.step()
            optimizer_updates += 1
            loss_total += float(loss.detach())
        val = evaluate_geometry(model, val_loader, device)
        row = {"epoch": epoch, "train_loss": loss_total / max(len(train_loader), 1), "val": val}
        history.append(row)
        print(json.dumps({"stage": "geometry", **row}), flush=True)
        if val["iou"] > best_iou:
            best_iou = val["iou"]
            best_epoch = epoch
            wait = 0
            torch.save({"model_state": model.state_dict(), "args": vars(args), "time_vector_names": args.time_vector_names}, args.geometry_dir / "model.pt")
        else:
            wait += 1
            if args.patience > 0 and wait >= args.patience:
                break
        if args.geometry_max_updates is not None and optimizer_updates >= args.geometry_max_updates:
            break
    checkpoint = torch.load(args.geometry_dir / "model.pt", map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state"])
    return model, {
        "best_epoch": best_epoch,
        "best_val_iou": best_iou,
        "optimizer_updates": optimizer_updates,
        "history": history,
        "init_checkpoint": init_info,
    }


def geometry_condition(geometry: torch.nn.Module, batch: dict[str, torch.Tensor], use_gt: torch.Tensor) -> torch.Tensor:
    with torch.no_grad():
        prediction = geometry(batch["x_field"], batch["x_vec"])
        predicted = torch.cat([
            torch.sigmoid(prediction["mask_logits"]),
            prediction["sdf"],
            prediction["sdf"].abs(),
        ], dim=1)
    target = torch.cat([batch["y_mask"], batch["y_sdf"], batch["y_sdf"].abs()], dim=1)
    return torch.where(use_gt[:, None, None, None], target, predicted)


def build_width_field(base: torch.Tensor, condition: torch.Tensor, clusters: int) -> torch.Tensor:
    initial = base[:, :clusters * 3]
    valid_coords = base[:, clusters * 3:]
    return torch.cat([initial, condition, valid_coords], dim=1)


def width_loss_weights(args: argparse.Namespace) -> dict[str, float]:
    return {
        "active": args.lambda_active,
        "log": args.lambda_log,
        "outside": args.lambda_outside,
        "smooth": args.lambda_smooth,
        "volume": 0.0,
        "wmean": 0.0,
        "scale_mean": 0.0,
        "profile": args.lambda_profile,
        "macro": 0.0,
        "geom_bins": args.lambda_geom_bins,
        "tip_zero": 0.0,
        "tip_mask_zero": 0.0,
        "pressure_aux": 0.0,
        "fvm": 0.0,
        "ddm": 0.0,
    }


@torch.no_grad()
def evaluate_cascade(geometry, width, arrays, vectors, indices, batch_size, device, width_scale, hard_threshold, by_time=True):
    clusters = arrays["y_mask"].shape[1]
    loader = DataLoader(QueryDataset(arrays, indices, vectors), batch_size=batch_size, shuffle=False, num_workers=0)
    groups: dict[str, dict[str, float]] = {"all": {"n": 0.0, "iou": 0.0, "dice": 0.0, "mae_sum": 0.0, "active_count": 0.0, "outside_sum": 0.0, "volume_error": 0.0}}
    geometry.eval(); width.eval()
    for batch in loader:
        batch = {key: value.to(device) for key, value in batch.items()}
        geo = geometry(batch["x_field"], batch["x_vec"])
        prob = torch.sigmoid(geo["mask_logits"])
        pred_mask = prob > hard_threshold
        condition = torch.cat([prob, geo["sdf"], geo["sdf"].abs()], dim=1)
        field = build_width_field(batch["x_field"], condition, clusters)
        pred_width = width(field, batch["x_vec"])["width"] * pred_mask.float()
        ymask = batch["y_mask"] > 0.5
        inter = (pred_mask & ymask).sum(dim=(1, 2, 3)).float()
        union = (pred_mask | ymask).sum(dim=(1, 2, 3)).float().clamp_min(1.0)
        denom = (pred_mask.sum(dim=(1, 2, 3)) + ymask.sum(dim=(1, 2, 3))).float().clamp_min(1.0)
        active_abs = torch.abs(pred_width - batch["y_width"]) * ymask.float()
        outside = pred_width * (~ymask).float()
        pred_volume = pred_width.sum(dim=(1, 2, 3))
        true_volume = batch["y_width"].sum(dim=(1, 2, 3)).clamp_min(1.0e-12)
        rows = ["all"]
        if by_time:
            start = int(sum(groups["all"].get("batch_count", 0.0) for _ in []))
            # The batch index positions are recovered from the original indices below.
            rows = []
            offset = groups["all"].get("seen", 0.0)
            for local, global_pos in enumerate(range(int(offset), int(offset) + len(inter))):
                t = str(float(arrays["time"][indices[global_pos]]))
                groups.setdefault(t, {"n": 0.0, "iou": 0.0, "dice": 0.0, "mae_sum": 0.0, "active_count": 0.0, "outside_sum": 0.0, "volume_error": 0.0})
                row = groups[t]
                row["n"] += 1.0
                row["iou"] += float(inter[local] / union[local])
                row["dice"] += float(2.0 * inter[local] / denom[local])
                row["mae_sum"] += float(active_abs[local].sum())
                row["active_count"] += float(ymask[local].sum())
                row["outside_sum"] += float(outside[local].sum())
                row["volume_error"] += float(torch.abs(pred_volume[local] - true_volume[local]) / true_volume[local])
        groups["all"]["n"] += float(len(inter))
        groups["all"]["iou"] += float((inter / union).sum())
        groups["all"]["dice"] += float((2.0 * inter / denom).sum())
        groups["all"]["mae_sum"] += float(active_abs.sum())
        groups["all"]["active_count"] += float(ymask.sum())
        groups["all"]["outside_sum"] += float(outside.sum())
        groups["all"]["volume_error"] += float((torch.abs(pred_volume - true_volume) / true_volume).sum())
        groups["all"]["seen"] = groups["all"].get("seen", 0.0) + len(inter)
    result = {}
    for key, row in groups.items():
        n = max(row["n"], 1.0)
        result[key] = {
            "samples": int(row["n"]),
            "iou": row["iou"] / n,
            "dice": row["dice"] / n,
            "width_mae_active": row["mae_sum"] / max(row["active_count"], 1.0),
            "outside_width": row["outside_sum"] / max(row["n"] * arrays["y_width"].shape[1] * arrays["y_width"].shape[2] * arrays["y_width"].shape[3], 1.0),
            "volume_relative_error": row["volume_error"] / n,
        }
    return result


def parse_times(text: str) -> set[float]:
    return {float(x.strip()) for x in text.split(",") if x.strip()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--eval-dataset-dir", type=Path, default=None, help="Optional independent dataset evaluated with the training-fitted time encoder.")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--max-cases", type=int, default=None, help="Small smoke-test subset; never use for formal results.")
    parser.add_argument("--protocol", choices=["terminal", "all", "interp"], default="all")
    parser.add_argument("--holdout-times", default="215,375,535")
    parser.add_argument("--backbone", choices=["resunet", "fno"], default="fno")
    parser.add_argument("--geometry-channels", type=int, default=24)
    parser.add_argument("--width-channels", type=int, default=24)
    parser.add_argument("--geometry-epochs", type=int, default=160)
    parser.add_argument("--width-epochs", type=int, default=160)
    parser.add_argument("--geometry-max-updates", type=int, default=None)
    parser.add_argument("--width-max-updates", type=int, default=None)
    parser.add_argument("--patience", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1.0e-3)
    parser.add_argument("--weight-decay", type=float, default=1.0e-4)
    parser.add_argument("--width-scale", type=float, default=0.05)
    parser.add_argument("--lambda-active", type=float, default=1.0)
    parser.add_argument("--lambda-log", type=float, default=0.5)
    parser.add_argument("--lambda-outside", type=float, default=0.1)
    parser.add_argument("--lambda-smooth", type=float, default=0.02)
    parser.add_argument("--lambda-profile", type=float, default=0.1)
    parser.add_argument("--lambda-geom-bins", type=float, default=0.1)
    parser.add_argument("--time-scale", type=float, default=1800.0)
    parser.add_argument("--mix-gt-ratio", type=float, default=0.6)
    parser.add_argument("--hard-threshold", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=40)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--init-geometry", type=Path)
    parser.add_argument("--init-width", type=Path)
    args = parser.parse_args()
    args.geometry_dir = args.out_dir / "geometry"
    args.width_dir = args.out_dir / "width"
    run_started = time.perf_counter()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    arrays = load_arrays(args.dataset_dir)
    if args.max_cases is not None:
        selected_cases = set(sorted({str(x) for x in arrays["case_id"]})[: args.max_cases])
        keep = np.asarray([str(x) in selected_cases for x in arrays["case_id"]], dtype=bool)
        arrays = {key: (value[keep] if getattr(value, "ndim", 0) > 0 and value.shape[0] == len(keep) and key != "vector_names" else value) for key, value in arrays.items()}
    names = [str(value) for value in arrays["vector_names"]]
    train_case, val_case, test_case = split_by_case(arrays["case_id"], args.split_seed, 0.15, 0.15)
    encoder = TimeEncoder(names, args.time_scale)
    init_protocol = args.init_geometry.parent.parent / "protocol.json" if args.init_geometry is not None else None
    if init_protocol is not None and init_protocol.exists():
        frozen = json.loads(init_protocol.read_text(encoding="utf-8"))
        encoder.mean = np.asarray(frozen["static_mean"], dtype=np.float32)
        encoder.std = np.asarray(frozen["static_std"], dtype=np.float32)
        if frozen.get("time_vector_names") != encoder.output_names:
            raise ValueError("initial checkpoint time-vector protocol does not match the requested encoder")
    else:
        encoder.fit(arrays["x_vec"][train_case])
    vectors = encoder.transform(arrays["x_vec"], arrays["time"])
    args.time_vector_names = encoder.output_names
    excluded = parse_times(args.holdout_times)
    if args.protocol == "terminal":
        train_idx = latest_indices(train_case, arrays["case_id"], arrays["time"])
        val_idx = latest_indices(val_case, arrays["case_id"], arrays["time"])
    else:
        train_idx = train_case[~time_mask(arrays["time"][train_case], excluded)] if args.protocol == "interp" else train_case
        val_idx = val_case[~time_mask(arrays["time"][val_case], excluded)] if args.protocol == "interp" else val_case
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    geometry, geometry_info = train_geometry(args, arrays, vectors, train_idx, val_idx, device, args.init_geometry)
    clusters = arrays["y_mask"].shape[1]
    width_in_channels = clusters * 3 + clusters * 3 + 5 + 2
    width = make_width(args, width_in_channels, vectors.shape[1], clusters, device)
    if args.init_width is not None:
        checkpoint = torch.load(args.init_width, map_location=device, weights_only=False)
        width.load_state_dict(checkpoint["model_state"], strict=True)
    train_loader = DataLoader(QueryDataset(arrays, train_idx, vectors), batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(QueryDataset(arrays, val_idx, vectors), batch_size=args.batch_size, shuffle=False, num_workers=0)
    optimizer = torch.optim.AdamW(width.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    loss_weights = width_loss_weights(args)
    best_mae = float("inf")
    wait = 0
    width_history = []
    width_optimizer_updates = 0
    args.width_dir.mkdir(parents=True, exist_ok=True)
    geometry.eval()
    for epoch in range(1, args.width_epochs + 1):
        width.train()
        loss_total = 0.0
        for batch in train_loader:
            if args.width_max_updates is not None and width_optimizer_updates >= args.width_max_updates:
                break
            batch = {key: value.to(device) for key, value in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            use_gt = torch.rand(batch["x_field"].shape[0], device=device) < args.mix_gt_ratio
            condition = geometry_condition(geometry, batch, use_gt)
            field = build_width_field(batch["x_field"], condition, clusters)
            output = width(field, batch["x_vec"])
            predicted = output["width"]
            support = condition[:, :clusters] > args.hard_threshold
            structured = predicted * support.float()
            loss_batch = dict(batch)
            loss_batch["x_field"] = field
            loss, _ = production_width_loss(
                structured,
                loss_batch,
                args.width_scale,
                loss_weights,
                pred_aux=output,
            )
            loss.backward()
            optimizer.step()
            width_optimizer_updates += 1
            loss_total += float(loss.detach())
        val_metrics = evaluate_cascade(geometry, width, arrays, vectors, val_idx, args.batch_size, device, args.width_scale, args.hard_threshold, by_time=False)["all"]
        row = {"epoch": epoch, "train_loss": loss_total / max(len(train_loader), 1), "val": val_metrics}
        width_history.append(row)
        print(json.dumps({"stage": "width", **row}), flush=True)
        if val_metrics["width_mae_active"] < best_mae:
            best_mae = val_metrics["width_mae_active"]
            wait = 0
            torch.save({"model_state": width.state_dict(), "args": vars(args), "time_vector_names": encoder.output_names}, args.width_dir / "model.pt")
        else:
            wait += 1
            if args.patience > 0 and wait >= args.patience:
                break
        if args.width_max_updates is not None and width_optimizer_updates >= args.width_max_updates:
            break
    width.load_state_dict(torch.load(args.width_dir / "model.pt", map_location=device, weights_only=False)["model_state"])
    test_result = evaluate_cascade(geometry, width, arrays, vectors, test_case, args.batch_size, device, args.width_scale, args.hard_threshold, by_time=True)
    val_result = evaluate_cascade(geometry, width, arrays, vectors, val_case, args.batch_size, device, args.width_scale, args.hard_threshold, by_time=True)
    external_result = None
    if args.eval_dataset_dir is not None:
        external_arrays = load_arrays(args.eval_dataset_dir)
        external_vectors = encoder.transform(external_arrays["x_vec"], external_arrays["time"])
        external_indices = np.arange(len(external_arrays["time"]), dtype=np.int64)
        external_result = evaluate_cascade(geometry, width, external_arrays, external_vectors, external_indices, args.batch_size, device, args.width_scale, args.hard_threshold, by_time=True)
    result = {
        "protocol": args.protocol,
        "backbone": args.backbone,
        "seed": args.seed,
        "split_seed": args.split_seed,
        "dataset_dir": str(args.dataset_dir),
        "time_encoding": {"scale_s": args.time_scale, "raw_removed": sorted(TIME_RAW_NAMES), "output_names": encoder.output_names},
        "mix_gt_ratio": args.mix_gt_ratio,
        "hard_threshold": args.hard_threshold,
        "width_scale_m": args.width_scale,
        "width_loss_weights": loss_weights,
        "parameter_count": {
            "geometry": int(sum(parameter.numel() for parameter in geometry.parameters())),
            "width": int(sum(parameter.numel() for parameter in width.parameters())),
        },
        "wall_time_seconds": time.perf_counter() - run_started,
        "split": {"train_cases": int(len(np.unique(arrays["case_id"][train_case]))), "val_cases": int(len(np.unique(arrays["case_id"][val_case]))), "test_cases": int(len(np.unique(arrays["case_id"][test_case])))},
        "geometry": geometry_info,
        "width": {
            "best_epoch": int(1 + np.argmin([row["val"]["width_mae_active"] for row in width_history])) if width_history else None,
            "optimizer_updates": width_optimizer_updates,
            "history": width_history,
        },
        "eval_val": val_result,
        "eval_test": test_result,
        "eval_external": external_result,
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    (args.out_dir / "protocol.json").write_text(json.dumps({"args": vars(args), "time_vector_names": encoder.output_names, "static_mean": encoder.mean.tolist(), "static_std": encoder.std.tolist()}, indent=2, default=str), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
