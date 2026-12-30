"""Portable datasets and the E1/E2 source and FMM-reference conventions.

Arrays use row=x2, column=x1. Targets are for evaluation only. This module
does not construct the large source-distance stacks used by the network.
"""
from __future__ import annotations

import json
from pathlib import Path
import tempfile

import numpy as np


def make_grid(n: int) -> np.ndarray:
    if n < 5:
        raise ValueError("The grid must have at least five nodes per axis")
    x, y = np.meshgrid(np.linspace(-1.0, 1.0, n), np.linspace(-1.0, 1.0, n))
    return np.stack((x, y), axis=-1)


def load_arrays(path) -> dict:
    """Load our NPZ format or a locally supplied, pickle-free legacy NPZ.

    Returns velocity, sources, mask, target and grid arrays; an integer
    train_count; and a metadata dictionary. The remaining samples are held out.
    """
    with np.load(path, allow_pickle=False) as archive:
        aliases = {
            "velocity": ("velocity", "speed", "Fs"),
            "sources": ("sources", "coords", "coord", "padded_coord"),
            "target": ("target", "solution"),
        }
        arrays = {}
        for name, choices in aliases.items():
            key = next((key for key in choices if key in archive), None)
            if key is None:
                raise ValueError(f"Dataset is missing {name}; accepted keys: {choices}")
            arrays[name] = np.asarray(archive[key], dtype=np.float32)
        velocity = arrays["velocity"]
        if velocity.ndim == 4 and velocity.shape[1] == 1:
            velocity = arrays["velocity"] = velocity[:, 0]
        if velocity.ndim != 3 or velocity.shape[1] != velocity.shape[2]:
            raise ValueError("velocity must have shape (N,H,H)")
        sources = arrays["sources"]
        if sources.ndim != 3 or sources.shape[0] != len(velocity) or sources.shape[2] != 2:
            raise ValueError("sources must have shape (N,K,2)")
        mask_key = next((key for key in ("coord_mask", "mask_coord", "source_mask", "mask")
                         if key in archive and archive[key].shape == sources.shape[:2]), None)
        arrays["mask"] = (np.asarray(archive[mask_key], dtype=bool) if mask_key
                          else np.ones(sources.shape[:2], dtype=bool))
        arrays["grid"] = (np.asarray(archive["grid"], dtype=np.float32) if "grid" in archive
                          else make_grid(velocity.shape[-1]).astype(np.float32))
        default_split = 4000 if len(velocity) >= 5000 else int(0.8 * len(velocity))
        arrays["train_count"] = int(archive["train_count"]) if "train_count" in archive else default_split
        arrays["metadata"] = json.loads(str(archive["metadata"])) if "metadata" in archive else {}
        if "reference_valid" in archive and not bool(archive["reference_valid"]):
            raise ValueError("The supplied dataset marks its FMM references as invalid")
    if arrays["target"].shape != velocity.shape:
        raise ValueError("target and velocity must have identical shapes")
    if arrays["grid"].shape != (*velocity.shape[1:], 2):
        raise ValueError("grid must have shape (H,H,2)")
    for key in ("velocity", "sources", "target", "grid"):
        if not np.isfinite(arrays[key]).all():
            raise ValueError(f"{key} contains non-finite values")
    if not (velocity > 0).all() or not arrays["mask"].any(axis=1).all():
        raise ValueError("Each speed must be positive and each sample must have an active source")
    if not 0 < arrays["train_count"] < len(velocity):
        raise ValueError("The dataset must contain nonempty training and held-out splits")
    return arrays


def save_arrays(path, arrays, metadata):
    """Write atomically and refuse to replace an existing dataset."""
    path = Path(path)
    if path.suffix != ".npz":
        raise ValueError("Use an .npz output filename")
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as stream:
            temporary = Path(stream.name)
            np.savez_compressed(
                stream, **{key: arrays[key] for key in ("velocity", "sources", "mask", "target", "grid")},
                train_count=np.int64(arrays["train_count"]), metadata=np.array(json.dumps(metadata)),
            )
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    print(f"Saved {len(arrays['velocity'])} samples to {path}", flush=True)


def add_generation_arguments(parser, grid=100):
    parser.add_argument("--count", type=int, default=5000, help="Total configurations")
    parser.add_argument("--train-count", type=int, default=4000)
    parser.add_argument("--grid", type=int, default=grid, help="Nodes per axis")
    parser.add_argument("--seed", type=int, default=20261214)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source-data", type=Path,
                        help="Convert an existing local NPZ instead of generating new samples")


def import_dataset(args, setting, geometry, field=None):
    """Convert supplied arrays without resampling sources or recomputing targets."""
    arrays = load_arrays(args.source_data)
    if len(arrays["velocity"]) != args.count:
        raise ValueError("--count must equal the number of supplied samples")
    if arrays["velocity"].shape[-1] != args.grid:
        raise ValueError("--grid must match the supplied dataset")
    expected_sources = {"points": 3, "curves": 100, "surface": 1}[geometry]
    if arrays["sources"].shape[1] != expected_sources:
        raise ValueError(f"Expected {expected_sources} source coordinates per configuration")
    if setting == "E1":
        grid = arrays["grid"].astype(np.float64)
        x, y = grid[..., 0], grid[..., 1]
        expected = analytic_speed(x, y, field)
        if not all(np.allclose(arrays["velocity"][start:start + 128], expected,
                              atol=1e-6, rtol=1e-6)
                   for start in range(0, args.count, 128)):
            raise ValueError("Supplied speeds do not match --field; references cannot be silently reused")
    if not 0 < args.train_count < args.count:
        raise ValueError("Require 0 < --train-count < --count")
    arrays["train_count"] = args.train_count
    metadata = {"setting": setting, "geometry": geometry, "field": field,
                "generation": "Imported supplied arrays unchanged; ordered split",
                "source_filename": args.source_data.name, "source_metadata": arrays["metadata"]}
    save_arrays(args.output, arrays, metadata)


def analytic_speed(x, y, field):
    if field == "original":
        return 1.0 + 2.0 * x**2
    if field == "quartic":
        return 1.0 + (2.0 * x**2 + 4.0 * y**4) / 6.0
    raise ValueError(f"Unknown analytic field: {field}")


def curve_levelset(x, y, rng):
    """Equal-probability perturbed circle and line constructions from the paper."""
    if rng.random() < 0.5:
        cx, cy = rng.uniform(-0.5, 0.5, 2)
        radius = rng.uniform(0.1, 0.7)
        amplitude = rng.uniform(0.0, 0.06)
        phi = np.hypot(x - cx, y - cy) - radius
        phi += amplitude * np.sin(2 * x) * np.cos(2 * y)
    else:
        theta = rng.uniform(0.0, np.pi)
        a, b = np.cos(theta), np.sin(theta)
        corners = np.array([-a - b, -a + b, a - b, a + b])
        c = -rng.uniform(corners.min(), corners.max())
        amplitude = rng.uniform(0.04, 0.12)
        phi = a * x + b * y + c + amplitude * np.sin(2 * x + 1.5 * y)
    if not phi.min() <= 0 <= phi.max():
        phi -= 0.5 * (phi.min() + phi.max())
    return phi


def _resample(points, count):
    arc = np.r_[0.0, np.linalg.norm(np.diff(points, axis=0), axis=1).cumsum()]
    if arc[-1] < 1e-12:
        return np.repeat(points[:1], count, axis=0)
    target = np.linspace(0.0, arc[-1], count)
    return np.column_stack([np.interp(target, arc, points[:, axis]) for axis in range(2)])


def sample_contours(phi, count=100):
    """Marching squares followed by length-proportional arclength sampling."""
    from skimage.measure import find_contours

    contours = [np.column_stack((c[:, 1], c[:, 0])) * 2 / (len(phi) - 1) - 1
                for c in find_contours(phi, 0.0)]
    if not contours:
        raise ValueError("The sampled level set has no zero contour")
    lengths = np.array([np.linalg.norm(np.diff(c, axis=0), axis=1).sum() for c in contours])
    if lengths.sum() < 1e-12:
        return _resample(contours[0], count)
    allocation = np.maximum(1, np.floor(count * lengths / lengths.sum()).astype(int))
    while allocation.sum() > count:
        allocation[allocation.argmax()] -= 1
    while allocation.sum() < count:
        allocation[np.argmax(count * lengths / lengths.sum() - allocation)] += 1
    return np.concatenate([_resample(c, k) for c, k in zip(contours, allocation) if k])


def generate_synthetic(args, setting):
    """Generate fresh samples; quartic geometry reproduces the seeded revision set."""
    import skfmm

    if args.source_data:
        import_dataset(args, setting, args.geometry, getattr(args, "field", None))
        return
    if not 0 < args.train_count < args.count:
        raise ValueError("Require 0 < --train-count < --count")
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output}")
    grid = make_grid(args.grid)
    x, y = grid[..., 0], grid[..., 1]
    h = 2.0 / (args.grid - 1)
    k = 3 if args.geometry == "points" else 100
    arrays = {"velocity": np.empty((args.count, args.grid, args.grid), np.float32),
              "target": np.empty((args.count, args.grid, args.grid), np.float32),
              "sources": np.empty((args.count, k, 2), np.float32),
              "mask": np.ones((args.count, k), bool),
              "grid": grid.astype(np.float32), "train_count": args.train_count}
    for index in range(args.count):
        rng = np.random.default_rng(np.random.SeedSequence([args.seed, index]))
        if setting == "E1":
            speed = analytic_speed(x, y, args.field)
        else:
            lower, upper = rng.uniform(1.0, 1.5), rng.uniform(0.5, 1.0)
            speed = np.where(y <= 0, lower, upper)
        if args.geometry == "curves":
            phi = curve_levelset(x, y, rng)
            coords = sample_contours(phi)
        else:
            candidates = np.flatnonzero(y.ravel() > 0) if setting == "E2" else np.arange(x.size)
            rows, cols = np.unravel_index(rng.choice(candidates, 3, replace=False), x.shape)
            coords = np.column_stack((x[rows, cols], y[rows, cols]))
            signed = np.ones(x.shape, dtype=np.float64)
            signed[rows, cols] = -1.0
            # Original point-reference convention: negative cells, then reinitialize.
            phi = skfmm.distance(signed, dx=h)
        arrays["velocity"][index] = speed
        arrays["sources"][index] = coords
        arrays["target"][index] = skfmm.travel_time(phi, speed, dx=h, order=2)
        if (index + 1) % 500 == 0:
            print(f"Generated {index + 1}/{args.count}", flush=True)
    metadata = {"setting": setting, "geometry": args.geometry,
                "field": getattr(args, "field", "piecewise"), "seed": args.seed,
                "rng": "default_rng(SeedSequence([seed,index]))",
                "grid_orientation": "row=x2, column=x1, both increasing from -1 to 1",
                "reference": "scikit-fmm order=2; continuous level set for curves; negative-cell distance reinitialization for points",
                "reproduction": "Fresh seeded configurations; historical E1-original/E2 random seeds were not retained"}
    save_arrays(args.output, arrays, metadata)
