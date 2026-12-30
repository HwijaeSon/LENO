#!/usr/bin/env python3
"""Prepare E3 surface-source data from locally supplied OpenFWI velocity arrays.

Expected folders: RAW_ROOT/CurveVel_A/*.npy and RAW_ROOT/Style_A/*.npy.
Arrays have shape (N,1,H,H) or (N,H,H); no download or resizing is performed.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.data import add_generation_arguments, import_dataset, make_grid, save_arrays


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_generation_arguments(parser, grid=70)
    parser.add_argument("--raw-root", type=Path, help="Folder containing CurveVel_A and Style_A")
    args = parser.parse_args()
    if args.source_data:
        import_dataset(args, "E3", "surface")
        return
    if args.raw_root is None:
        parser.error("--raw-root is required unless --source-data is supplied")
    if not 0 < args.train_count < args.count or args.train_count % 2 or args.count % 2:
        parser.error("Both splits must be nonempty and even for the balanced two-family mixture")
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output}")
    import skfmm

    rng = np.random.default_rng(args.seed)
    records = {"train": [], "held_out": []}
    loaded = {}
    for family in ("CurveVel_A", "Style_A"):
        candidates = []
        for path in sorted((args.raw_root / family).glob("*.npy")):
            raw = np.load(path, mmap_mode="r", allow_pickle=False)
            if raw.ndim not in (3, 4) or raw.shape[-2:] != (args.grid, args.grid):
                raise ValueError(f"Unexpected velocity shape {raw.shape} in {path.name}")
            if raw.ndim == 4 and raw.shape[1] != 1:
                raise ValueError(f"Expected one velocity channel in {path.name}")
            key = f"{family}/{path.name}"
            loaded[key] = raw
            candidates.extend((key, i) for i in range(len(raw)))
        if len(candidates) < args.count // 2:
            raise ValueError(f"Need at least {args.count // 2} velocity fields in {family}")
        selected = rng.choice(len(candidates), args.count // 2, replace=False)
        for j, index in enumerate(selected):
            split = "train" if j < args.train_count // 2 else "held_out"
            records[split].append(candidates[index])
    for split in records:
        rng.shuffle(records[split])
    records = records["train"] + records["held_out"]
    grid = make_grid(args.grid)
    x, y = grid[..., 0], grid[..., 1]
    h = 2.0 / (args.grid - 1)
    arrays = {"velocity": np.empty((args.count, args.grid, args.grid), np.float32),
              "target": np.empty((args.count, args.grid, args.grid), np.float32),
              "sources": np.empty((args.count, 1, 2), np.float32),
              "mask": np.ones((args.count, 1), bool),
              "grid": grid.astype(np.float32), "train_count": args.train_count}
    mapping = []
    speed_hashes = {"train": set(), "held_out": set()}
    for index, (filename, raw_index) in enumerate(records):
        raw = loaded[filename][raw_index]
        raw = np.array(raw[0] if raw.ndim == 3 else raw, dtype=np.float32)
        if not np.isfinite(raw).all():
            raise ValueError(f"Non-finite velocity field in {filename}, sample {raw_index}")
        speed = (raw - raw.min()) / (raw.max() - raw.min() + 1e-8)
        speed = (0.5 + 1.5 * speed).astype(np.float32)
        split = "train" if index < args.train_count else "held_out"
        speed_hashes[split].add(hashlib.sha256(speed.tobytes()).digest())
        source_rng = np.random.default_rng(np.random.SeedSequence([args.seed, index, 314159]))
        row, col = args.grid - 1, int(source_rng.integers(2, args.grid - 2))
        distance = np.hypot(x - x[row, col], y - y[row, col])
        # Match the manuscript experiment: half-cell circle, source shift, clipping.
        phi = (distance - 0.5 * h).astype(np.float32)
        target = skfmm.travel_time(phi.astype(np.float64), speed.astype(np.float64),
                                  dx=np.array([h, h]), order=2)
        target = np.maximum(target - target[row, col], 0.0)
        arrays["velocity"][index] = speed
        arrays["target"][index] = target
        arrays["sources"][index, 0] = [x[row, col], y[row, col]]
        mapping.append({"file": filename, "index": int(raw_index), "source_column": col})
        if (index + 1) % 500 == 0:
            print(f"Generated {index + 1}/{args.count}", flush=True)
    if speed_hashes["train"] & speed_hashes["held_out"]:
        raise ValueError("Identical normalized velocity fields occur in both splits; supply distinct raw media")
    metadata = {"setting": "E3", "geometry": "surface", "seed": args.seed,
                "families": ["CurveVel_A", "Style_A"], "mixture": "Balanced separately within each split",
                "source": "One point on x2=+1; uniform columns 2,...,H-3",
                "normalization": "float32: z=(raw-min)/(max-min+1e-8); F=0.5+1.5*z",
                "orientation": "Raw arrays unchanged; last row is x2=+1",
                "reference": "phi=float32(distance-h/2); order-2 scikit-fmm; subtract source value and clip at zero",
                "reproduction": "Fresh seeded media/source selection, not the original saved sample ordering",
                "samples": mapping}
    save_arrays(args.output, arrays, metadata)


if __name__ == "__main__":
    main()
