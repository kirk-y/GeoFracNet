#!/usr/bin/env python3
"""Evaluate a frozen time-query GeoFracNet cascade on an external dataset."""

from __future__ import annotations

import argparse
import json
from argparse import Namespace
from pathlib import Path

import numpy as np
import torch

from train_geofracnet_time_query import (
    TimeEncoder,
    evaluate_cascade,
    load_arrays,
    make_geometry,
    make_width,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()

    protocol = json.loads((args.run_dir / "protocol.json").read_text(encoding="utf-8"))
    model_args = Namespace(**protocol["args"])
    arrays = load_arrays(args.dataset_dir)
    names = [str(value) for value in arrays["vector_names"]]

    encoder = TimeEncoder(names, float(model_args.time_scale))
    encoder.mean = np.asarray(protocol["static_mean"], dtype=np.float32)
    encoder.std = np.asarray(protocol["static_std"], dtype=np.float32)
    if protocol["time_vector_names"] != encoder.output_names:
        raise ValueError("Checkpoint and evaluation time-vector definitions differ")
    vectors = encoder.transform(arrays["x_vec"], arrays["time"])

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    clusters = int(arrays["y_mask"].shape[1])
    geometry = make_geometry(
        model_args,
        int(arrays["x_field"].shape[1]),
        int(vectors.shape[1]),
        clusters,
        device,
    )
    geometry_checkpoint = args.run_dir / "geometry" / "model.pt"
    geometry.load_state_dict(
        torch.load(geometry_checkpoint, map_location=device, weights_only=False)["model_state"],
        strict=True,
    )

    width_in_channels = clusters * 3 + clusters * 3 + 5 + 2
    width = make_width(model_args, width_in_channels, int(vectors.shape[1]), clusters, device)
    width_checkpoint = args.run_dir / "width" / "model.pt"
    width.load_state_dict(
        torch.load(width_checkpoint, map_location=device, weights_only=False)["model_state"],
        strict=True,
    )

    indices = np.arange(len(arrays["time"]), dtype=np.int64)
    metrics = evaluate_cascade(
        geometry,
        width,
        arrays,
        vectors,
        indices,
        args.batch_size,
        device,
        float(model_args.width_scale),
        float(model_args.hard_threshold),
        by_time=True,
    )
    result = {
        "run_dir": str(args.run_dir),
        "dataset_dir": str(args.dataset_dir),
        "geometry_checkpoint": str(geometry_checkpoint),
        "width_checkpoint": str(width_checkpoint),
        "device": str(device),
        "batch_size": args.batch_size,
        "time_encoding_scale_s": float(model_args.time_scale),
        "hard_threshold": float(model_args.hard_threshold),
        "metrics": metrics,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
