"""Evaluate a selected checkpoint and optionally plot one held-out example."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .data import load_arrays
from .model import LENO
from .training import MODEL_KEYS, Configurations, evaluate, prepare_arrays


def main(experiment, model_class=LENO):
    parser = argparse.ArgumentParser(description=f"Evaluate the {experiment} model against FMM references.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--split", choices=("train", "held-out"), default="held-out")
    parser.add_argument("--sample", type=int, default=0, help="Index within the chosen split to plot")
    parser.add_argument("--figure", type=Path, help="Optional PDF/PNG: velocity, FMM, prediction, absolute error")
    parser.add_argument("--output", type=Path, help="Optional metrics JSON")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.batch_size < 1 or args.threads < 1:
        parser.error("--batch-size and --threads must be positive")
    torch.set_num_threads(args.threads)
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    config = saved["config"]
    if config["setting"] != experiment:
        parser.error(f"Checkpoint belongs to {config['setting']}, not {experiment}")
    arrays = load_arrays(args.data)
    if arrays["train_count"] != config["n_train"]:
        parser.error("Dataset split does not match the checkpoint")
    if len(arrays["velocity"]) < config["n_train"] + config["n_validation"]:
        parser.error("Dataset has too few configurations")
    arrays, grid = prepare_arrays(arrays, config)
    if arrays["sources"].shape[1] != config["n_sources"]:
        parser.error("Dataset source count does not match the checkpoint")
    device = torch.device(args.device)
    model = model_class(**{key: config[key] for key in MODEL_KEYS if key in config}).to(device)
    model.load_state_dict(saved["model_state_dict"])
    del saved
    grid = grid.to(device)
    start, count = ((0, config["n_train"]) if args.split == "train"
                    else (config["n_train"], config["n_validation"]))
    dataset = Configurations(arrays, start, count)
    if not 0 <= args.sample < count:
        parser.error("--sample is outside the requested split")
    config["evaluation_batch_size"] = args.batch_size
    metrics = evaluate(model, dataset, grid, device, config)
    metrics.update(split=args.split, smoke_test=config.get("smoke_test", False))
    print(json.dumps(metrics, indent=2))
    if args.output:
        if args.output.exists():
            raise FileExistsError(f"Refusing to overwrite {args.output}")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(metrics, indent=2) + "\n")
    if args.figure:
        if args.figure.exists():
            raise FileExistsError(f"Refusing to overwrite {args.figure}")
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        sample = dataset[args.sample]
        with torch.no_grad():
            prediction = model(*(sample[key][None].to(device) for key in ("velocity", "sources", "mask")),
                               grid=grid)[0].cpu().numpy()
        velocity, reference = sample["velocity"].numpy(), sample["target"].numpy()
        figure, axes = plt.subplots(1, 4, figsize=(15, 3.6), layout="constrained")
        values = (velocity, reference, prediction, np.abs(prediction - reference))
        titles = ("Velocity", "FMM reference", "LENO prediction", "Absolute error")
        sources = sample["sources"][sample["mask"]].numpy()
        vmax = max(float(reference.max()), float(prediction.max()))
        for i, (ax, value, title) in enumerate(zip(axes, values, titles)):
            limits = dict(vmin=0, vmax=vmax) if i in (1, 2) else {}
            plot = ax.imshow(value, origin="lower", extent=(-1, 1, -1, 1), **limits)
            if i:
                ax.scatter(sources[:, 0], sources[:, 1], c="white", s=8)
            ax.set(title=title, xlabel="$x_1$", ylabel="$x_2$")
            figure.colorbar(plot, ax=ax)
        args.figure.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(args.figure, dpi=160)
        plt.close(figure)
