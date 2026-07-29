#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
from pathlib import Path


IDENTITY_COLUMNS = ("case_id", "variant", "nclu")


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare GeoFracNet metrics with the frozen reference.")
    parser.add_argument("actual", type=Path)
    parser.add_argument(
        "--expected",
        type=Path,
        default=Path("artifacts/minimal_test/expected/per_case_all.csv"),
    )
    parser.add_argument("--atol", type=float, default=1.0e-6)
    args = parser.parse_args()

    actual = read_rows(args.actual)
    expected = read_rows(args.expected)
    if len(actual) != len(expected):
        raise SystemExit(f"row-count mismatch: actual={len(actual)}, expected={len(expected)}")

    failures: list[str] = []
    for row_number, (actual_row, expected_row) in enumerate(zip(actual, expected), start=2):
        for column in IDENTITY_COLUMNS:
            if actual_row[column] != expected_row[column]:
                failures.append(
                    f"row {row_number}, {column}: {actual_row[column]!r} != {expected_row[column]!r}"
                )
        for column in expected_row.keys() - IDENTITY_COLUMNS:
            difference = abs(float(actual_row[column]) - float(expected_row[column]))
            if difference > args.atol:
                failures.append(f"row {row_number}, {column}: abs diff {difference:.6g}")

    if failures:
        preview = "\n".join(failures[:20])
        raise SystemExit(f"verification failed ({len(failures)} differences):\n{preview}")
    print(f"verified {len(actual)} rows with absolute tolerance {args.atol:g}")


if __name__ == "__main__":
    main()
