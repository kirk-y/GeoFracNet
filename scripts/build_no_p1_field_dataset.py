from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a field dataset with P1 macro vector and spatial macro priors removed.")
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    arrays = dict(np.load(args.source_dir / "dataset.npz", allow_pickle=True))
    x_vec = arrays["x_vec"].astype(np.float32).copy()
    x_field = arrays["x_field"].astype(np.float32).copy()
    vector_names = [str(x) for x in arrays["vector_names"]]
    macro_idx = [i for i, name in enumerate(vector_names) if name.startswith("macro_")]
    clusters = arrays["y_mask"].shape[1]
    macro_field_slice = [clusters * 4, clusters * 6]

    if macro_idx:
        x_vec[:, macro_idx] = 0.0
    if x_field.shape[1] >= clusters * 6 + 2:
        x_field[:, macro_field_slice[0]:macro_field_slice[1]] = 0.0

    arrays["x_vec"] = x_vec
    arrays["x_field"] = x_field
    meta = {}
    if "meta_json" in arrays:
        try:
            meta = json.loads(str(arrays["meta_json"]))
        except Exception:
            meta = {"source_meta_json": str(arrays["meta_json"])}
    meta.update({
        "source_dataset": str(args.source_dir),
        "no_p1_macro_vector_indices": macro_idx,
        "no_p1_macro_vector_names": [vector_names[i] for i in macro_idx],
        "no_p1_macro_field_slice": macro_field_slice,
        "purpose": "strict P2 no-P1 geometry training/evaluation",
    })
    arrays["meta_json"] = json.dumps(meta, ensure_ascii=False)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out_dir / "dataset.npz", **arrays)
    summary = {
        "source_dataset": str(args.source_dir),
        "out_dir": str(args.out_dir),
        "x_field_shape": list(x_field.shape),
        "x_vec_shape": list(x_vec.shape),
        "macro_vector_indices": macro_idx,
        "macro_vector_names": [vector_names[i] for i in macro_idx],
        "macro_field_slice": macro_field_slice,
        "samples": int(x_vec.shape[0]),
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
