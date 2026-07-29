#!/usr/bin/env python3
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the bounded GeoFracNet training smoke test.")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results" / "smoke_train")
    args = parser.parse_args()
    command = [
        sys.executable,
        str(ROOT / "scripts" / "train_geofracnet_time_query.py"),
        "--dataset-dir", str(ROOT / "artifacts" / "smoke_train"),
        "--out-dir", str(args.out_dir),
        "--protocol", "all",
        "--backbone", "resunet",
        "--geometry-channels", "8",
        "--width-channels", "8",
        "--geometry-epochs", "2",
        "--width-epochs", "2",
        "--geometry-max-updates", "4",
        "--width-max-updates", "4",
        "--patience", "2",
        "--batch-size", "4",
        "--seed", "7",
        "--split-seed", "7",
    ]
    subprocess.run(command, check=True, cwd=ROOT)
    required = [
        args.out_dir / "geometry" / "model.pt",
        args.out_dir / "width" / "model.pt",
        args.out_dir / "protocol.json",
        args.out_dir / "metrics.json",
    ]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise SystemExit(f"smoke training did not produce required files: {missing}")
    print(f"smoke training passed: {args.out_dir}")


if __name__ == "__main__":
    main()
