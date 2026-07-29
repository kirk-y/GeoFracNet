#!/usr/bin/env python3
"""Prepare fixed 600 s replay plus stratified Ta1200 adaptation datasets."""

from __future__ import annotations

import argparse
import random
import re
from pathlib import Path

import numpy as np


KEYS = ["x_field", "x_vec", "y_mask", "y_sdf", "y_width", "case_id", "time", "vector_names"]


def load(path: Path) -> dict[str, np.ndarray]:
    with np.load(path / "dataset.npz", allow_pickle=True) as archive:
        return {key: archive[key] for key in KEYS}


def cluster_of(case_id: str, vector_row: np.ndarray, names: list[str]) -> int:
    match = re.search(r"_n(\d+)_", case_id)
    if match:
        return int(match.group(1))
    return int(round(float(vector_row[names.index("Nclu")])) )


def prefix_case_ids(arrays: dict[str, np.ndarray], prefix: str) -> dict[str, np.ndarray]:
    out = dict(arrays)
    out["case_id"] = np.asarray([f"{prefix}{value}" for value in arrays["case_id"]])
    return out


def retain_training_cases(arrays: dict[str, np.ndarray], split_seed: int, val_fraction: float = 0.15, test_fraction: float = 0.15) -> dict[str, np.ndarray]:
    cases = sorted({str(value) for value in arrays["case_id"]})
    random.Random(split_seed).shuffle(cases)
    n_test = max(1, round(len(cases) * test_fraction))
    n_val = max(1, round(len(cases) * val_fraction))
    train_cases = set(cases[n_test + n_val:])
    keep = np.asarray([str(value) in train_cases for value in arrays["case_id"]], dtype=bool)
    return {key: (value[keep] if key != "vector_names" else value) for key, value in arrays.items()}


def concat(left: dict[str, np.ndarray], right: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    out = {}
    for key in KEYS:
        if key == "vector_names":
            out[key] = left[key]
        else:
            out[key] = np.concatenate([left[key], right[key]], axis=0)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--replay-dataset", type=Path, required=True)
    parser.add_argument("--adapt-dataset", type=Path, required=True)
    parser.add_argument("--out-root", type=Path, required=True)
    parser.add_argument("--sizes", default="10,25,50,100,all")
    parser.add_argument("--seed", type=int, default=20260720)
    parser.add_argument("--replay-split-seed", type=int, default=42)
    args = parser.parse_args()
    replay = prefix_case_ids(retain_training_cases(load(args.replay_dataset), args.replay_split_seed), "D600_")
    adapt = prefix_case_ids(load(args.adapt_dataset), "D1200_")
    names = [str(value) for value in adapt["vector_names"]]
    cases = sorted({str(value) for value in adapt["case_id"]})
    case_cluster = {
        case: cluster_of(case, adapt["x_vec"][np.flatnonzero(adapt["case_id"] == case)[0]], names)
        for case in cases
    }
    rng = np.random.default_rng(args.seed)
    pools = {cluster: [case for case in cases if case_cluster[case] == cluster] for cluster in sorted(set(case_cluster.values()))}
    for pool in pools.values():
        rng.shuffle(pool)
    for size_text in [value.strip() for value in args.sizes.split(",") if value.strip()]:
        if size_text == "all":
            selected = set(cases)
        else:
            size = int(size_text)
            selected = set()
            offsets = {cluster: 0 for cluster in pools}
            while len(selected) < min(size, len(cases)):
                for cluster in sorted(pools):
                    if pools[cluster] and offsets[cluster] < len(pools[cluster]):
                        selected.add(pools[cluster][offsets[cluster]])
                        offsets[cluster] += 1
                    if len(selected) >= size:
                        break
        keep = np.asarray([str(value) in selected for value in adapt["case_id"]], dtype=bool)
        subset = {key: (value[keep] if key != "vector_names" else value) for key, value in adapt.items()}
        combined = concat(replay, subset)
        out_dir = args.out_root / f"adapt_{size_text}"
        out_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out_dir / "dataset.npz", **combined)
        (out_dir / "summary.txt").write_text(
            f"replay_cases={len(set(replay['case_id']))}\n"
            f"adapt_cases={len(selected)}\n"
            f"adapt_cluster_counts={{{', '.join(f'{c}: {sum(case_cluster[x] == c for x in selected)}' for c in sorted(pools))}}}\n",
            encoding="utf-8",
        )
        print(out_dir)


if __name__ == "__main__":
    main()
