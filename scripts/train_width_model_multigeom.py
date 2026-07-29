from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from train_global_field_model import Standardizer, split_by_case  # noqa: E402
from train_width_model import apply_width_structure, compute_loss, evaluate  # noqa: E402
from v4_width.models import get_width_model_class  # noqa: E402


class MultiGeometryWidthDataset(Dataset):
    def __init__(
        self,
        sources: list[dict[str, np.ndarray]],
        indices: np.ndarray,
        scaler: Standardizer,
        mode: str = "random",
        source_index: int = 0,
        source_weights: list[float] | None = None,
        geometry_input_mode: str = "full",
    ):
        self.sources = sources
        self.indices = indices.astype(np.int64)
        self.scaler = scaler
        self.mode = mode
        self.source_index = int(source_index)
        self.source_weights = source_weights
        self.geometry_input_mode = geometry_input_mode
        ref = sources[0]
        self.x_vec_raw_all = ref["x_vec"].astype(np.float32)
        self.x_vec_all = scaler.transform(self.x_vec_raw_all)
        self.y_mask_all = ref["y_mask"].astype(np.float32)
        self.y_width_all = ref["y_width"].astype(np.float32)
        self.case_id_all = ref["case_id"]
        for src in sources[1:]:
            if src["x_width_field"].shape != ref["x_width_field"].shape:
                raise ValueError("source x_width_field shapes differ")
            if not np.array_equal(src["case_id"], ref["case_id"]):
                raise ValueError("source case_id order differs")

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        real_idx = int(self.indices[idx])
        if self.mode == "random":
            src_i = random.choices(range(len(self.sources)), weights=self.source_weights, k=1)[0]
        else:
            src_i = self.source_index
        src = self.sources[src_i]
        x_field = src["x_width_field"][real_idx].astype(np.float32).copy()
        clusters = int(self.y_width_all.shape[1])
        support_mask = x_field[clusters * 3:clusters * 4].copy()
        if self.geometry_input_mode == "none":
            x_field[clusters * 3:clusters * 6] = 0.0
        elif self.geometry_input_mode != "full":
            raise ValueError(f"unsupported geometry_input_mode: {self.geometry_input_mode}")
        return {
            "x_field": torch.from_numpy(x_field),
            "support_mask": torch.from_numpy(support_mask),
            "x_vec": torch.from_numpy(self.x_vec_all[real_idx]),
            "x_vec_raw": torch.from_numpy(self.x_vec_raw_all[real_idx]),
            "y_mask": torch.from_numpy(self.y_mask_all[real_idx]),
            "y_width": torch.from_numpy(self.y_width_all[real_idx]),
        }


def model_class(name: str):
    return get_width_model_class(name)


def count_trainable_parameters(model: torch.nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


@torch.no_grad()
def measure_inference_seconds_per_case(model: torch.nn.Module, loader: DataLoader, device: torch.device, repeats: int = 5) -> dict[str, float]:
    model.eval()
    values: list[float] = []
    for _ in range(max(1, repeats)):
        total = 0
        if device.type == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        for batch in loader:
            x_field = batch["x_field"].to(device)
            x_vec = batch["x_vec"].to(device)
            _ = model(x_field, x_vec)
            total += int(x_field.shape[0])
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        if total > 0:
            values.append(elapsed / float(total))
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(arr.mean()),
        "median": float(np.median(arr)),
        "std": float(arr.std()),
        "repeats": int(len(values)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train P3 width model with random mixed geometry sources.")
    parser.add_argument("--dataset-dir", type=Path, required=True, help="Primary/target dataset used for split, scaling, validation, and test.")
    parser.add_argument("--extra-dataset-dir", type=Path, action="append", default=[])
    parser.add_argument("--source-weight", type=float, action="append", default=[], help="Sampling weights for primary then extra geometry sources.")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--init-checkpoint", type=Path, default=None, help="Optional checkpoint used to initialize model weights before training.")
    parser.add_argument("--model", choices=["none", "concat", "film"], default="film")
    parser.add_argument("--architecture", choices=["direct", "fno", "uno", "ufno", "wno_lite", "deeponet", "shapescale", "shapescale_taper", "shapescale_geomscale"], default="fno")
    parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1.0e-3)
    parser.add_argument("--weight-decay", type=float, default=1.0e-4)
    parser.add_argument("--width-scale", type=float, default=0.05)
    parser.add_argument("--lambda-active", type=float, default=1.0)
    parser.add_argument("--lambda-log", type=float, default=0.5)
    parser.add_argument("--lambda-outside", type=float, default=0.1)
    parser.add_argument("--lambda-smooth", type=float, default=0.02)
    parser.add_argument("--lambda-volume", type=float, default=0.0)
    parser.add_argument("--lambda-wmean", type=float, default=0.0)
    parser.add_argument("--lambda-scale-mean", type=float, default=0.0)
    parser.add_argument("--lambda-profile", type=float, default=0.0)
    parser.add_argument("--lambda-macro", type=float, default=0.0)
    parser.add_argument("--lambda-geom-bins", type=float, default=0.0)
    parser.add_argument("--hard-support", action="store_true")
    parser.add_argument(
        "--geometry-input-mode",
        choices=["full", "none"],
        default="full",
        help="Use all terminal geometry channels or hide them from the network; the support mask remains available only to hard-support postprocessing.",
    )
    parser.add_argument("--seed", type=int, default=40, help="Model initialization and training RNG seed.")
    parser.add_argument("--split-seed", type=int, default=None, help="Dataset split seed; defaults to --seed for backward compatibility.")
    parser.add_argument("--selection-alpha-wmean", type=float, default=0.0)
    parser.add_argument("--selection-alpha-wmax", type=float, default=0.0)
    parser.add_argument("--selection-alpha-outside", type=float, default=0.0)
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--test-fraction", type=float, default=0.15)
    parser.add_argument("--early-stop-min-epochs", type=int, default=0)
    parser.add_argument("--early-stop-patience", type=int, default=0)
    parser.add_argument("--early-stop-min-delta", type=float, default=1.0e-7)
    parser.add_argument("--lr-patience", type=int, default=0)
    parser.add_argument("--lr-factor", type=float, default=0.5)
    parser.add_argument("--min-lr", type=float, default=1.0e-6)
    parser.add_argument("--timing-repeats", type=int, default=5)
    args = parser.parse_args()

    torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed)
    source_paths = [args.dataset_dir] + list(args.extra_dataset_dir)
    sources = [dict(np.load(p / "dataset.npz", allow_pickle=True)) for p in source_paths]
    source_weights = list(args.source_weight) if args.source_weight else None
    if source_weights is not None and len(source_weights) != len(sources):
        raise ValueError("--source-weight must be provided once per primary/extra dataset source")
    arrays = sources[0]
    split_seed = args.seed if args.split_seed is None else args.split_seed
    train_idx, val_idx, test_idx = split_by_case(arrays["case_id"], split_seed, args.val_fraction, args.test_fraction)
    scaler = Standardizer().fit(arrays["x_vec"][train_idx].astype(np.float32))
    train_ds = MultiGeometryWidthDataset(sources, train_idx, scaler, mode="random", source_weights=source_weights, geometry_input_mode=args.geometry_input_mode)
    val_ds = MultiGeometryWidthDataset(sources, val_idx, scaler, mode="fixed", source_index=0, geometry_input_mode=args.geometry_input_mode)
    test_ds = MultiGeometryWidthDataset(sources, test_idx, scaler, mode="fixed", source_index=0, geometry_input_mode=args.geometry_input_mode)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)
    vector_names = [str(x) for x in arrays["vector_names"]]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cls = model_class(args.architecture)
    model = cls(arrays["x_width_field"].shape[1], arrays["x_vec"].shape[1], arrays["y_width"].shape[1], args.base_channels, args.model, args.width_scale).to(device)
    model.hard_support = args.hard_support
    if args.init_checkpoint is not None:
        init_ckpt = torch.load(args.init_checkpoint, map_location=device, weights_only=False)
        model.load_state_dict(init_ckpt["model_state"], strict=False)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt,
        mode="min",
        factor=args.lr_factor,
        patience=args.lr_patience,
        min_lr=args.min_lr,
    ) if args.lr_patience > 0 else None
    weights = {"active": args.lambda_active, "log": args.lambda_log, "outside": args.lambda_outside, "smooth": args.lambda_smooth, "volume": args.lambda_volume, "wmean": args.lambda_wmean, "scale_mean": args.lambda_scale_mean, "profile": args.lambda_profile, "macro": args.lambda_macro, "geom_bins": args.lambda_geom_bins}
    args.out_dir.mkdir(parents=True, exist_ok=True)
    best = float("inf")
    best_active_mae = float("inf")
    best_path = args.out_dir / "model.pt"
    active_best_path = args.out_dir / "active_best_model.pt"
    history = []
    epochs_without_improvement = 0
    stopped_early = False
    for epoch in range(1, args.epochs + 1):
        model.train(); acc = {}; nb = 0
        for batch in train_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            opt.zero_grad()
            pred_aux = model(batch["x_field"], batch["x_vec"])
            pred = apply_width_structure(pred_aux["width"], batch, args.hard_support)
            loss, logs = compute_loss(pred, batch, args.width_scale, weights, pred_aux)
            loss.backward(); opt.step()
            for k, v in logs.items(): acc[k] = acc.get(k, 0.0) + v
            nb += 1
        train_logs = {k: v / max(nb, 1) for k, v in acc.items()}
        val = evaluate(model, val_loader, device, args.width_scale, vector_names)
        row = {"epoch": epoch, "train": train_logs, "val": val}
        history.append(row); print(json.dumps(row))
        selection_score = (val["active_mae"] + args.selection_alpha_wmean * val["rel_wmean_error"] + args.selection_alpha_wmax * val["rel_wmax_error"] + args.selection_alpha_outside * val["outside_width"])
        row["selection_score"] = selection_score
        checkpoint = {"model_state": model.state_dict(), "args": {**vars(args), "split_seed": split_seed, "source_paths": [str(p) for p in source_paths], "source_weights": source_weights, "primary_dataset_dir": str(args.dataset_dir)}, "selection_score": selection_score, "selection_val": val, "vector_mean": scaler.mean, "vector_std": scaler.std, "vector_names": vector_names}
        if val["active_mae"] < best_active_mae:
            best_active_mae = val["active_mae"]
            torch.save(checkpoint, active_best_path)
        if selection_score < best:
            best = selection_score
            epochs_without_improvement = 0
            torch.save(checkpoint, best_path)
        else:
            epochs_without_improvement += 1
        if scheduler is not None:
            scheduler.step(selection_score)
        row["lr"] = [float(group["lr"]) for group in opt.param_groups]
        if (
            args.early_stop_patience > 0
            and epoch >= args.early_stop_min_epochs
            and epochs_without_improvement >= args.early_stop_patience
        ):
            stopped_early = True
            print(json.dumps({"early_stop_epoch": epoch, "best_selection_score": best}), flush=True)
            break
    test_active_best = None
    if active_best_path.exists():
        active_ckpt = torch.load(active_best_path, map_location=device, weights_only=False)
        model.load_state_dict(active_ckpt["model_state"], strict=False)
        test_active_best = evaluate(model, test_loader, device, args.width_scale, vector_names)
    if best_path.exists():
        ckpt = torch.load(best_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state"], strict=False)
    test = evaluate(model, test_loader, device, args.width_scale, vector_names)
    timing = measure_inference_seconds_per_case(model, test_loader, device, args.timing_repeats)
    metrics = {
        "best_selection_score": best,
        "best_val_active_mae": best_active_mae,
        "selection_weights": {"wmean": args.selection_alpha_wmean, "wmax": args.selection_alpha_wmax, "outside": args.selection_alpha_outside},
        "model_seed": args.seed,
        "split_seed": split_seed,
        "architecture": args.architecture,
        "base_channels": args.base_channels,
        "trainable_parameters": count_trainable_parameters(model),
        "inference_seconds_per_case": timing,
        "convergence": {
            "requested_epochs": int(args.epochs),
            "completed_epochs": int(len(history)),
            "stopped_early": bool(stopped_early),
            "early_stop_min_epochs": int(args.early_stop_min_epochs),
            "early_stop_patience": int(args.early_stop_patience),
            "final_lr": [float(group["lr"]) for group in opt.param_groups],
        },
        "test": test,
        "test_active_best": test_active_best,
        "num_train": len(train_idx),
        "num_val": len(val_idx),
        "num_test": len(test_idx),
        "source_paths": [str(p) for p in source_paths],
        "source_weights": source_weights,
        "history": history[-5:],
    }
    (args.out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (args.out_dir / "history.jsonl").write_text("\n".join(json.dumps(x) for x in history) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
