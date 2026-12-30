"""Physics-only training and checkpoint selection for the main experiments."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import random

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .data import load_arrays
from .model import LENO, real_parameter_count
from .physics import physics_loss

ROOT = Path(__file__).resolve().parents[1]
MODEL_KEYS = ("grid_size", "n_sources", "latent_dim", "trunk_width", "width",
              "modes", "n_layers", "activation_checkpointing")


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.use_deterministic_algorithms(False)


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prepare_arrays(arrays, config):
    """Use the original PyTorch query grid and analytic E1 speed arithmetic."""
    declared_setting = arrays["metadata"].get("setting")
    if declared_setting and declared_setting != config["setting"]:
        raise ValueError(f"Dataset belongs to {declared_setting}, not {config['setting']}")
    declared_field = arrays["metadata"].get("field")
    allowed_fields = {config["field"]}
    if config["field"] == "quartic_normalized":
        allowed_fields.add("quartic")
    if declared_field and declared_field not in allowed_fields:
        raise ValueError(f"Dataset field {declared_field!r} differs from {config['field']!r}")
    axis = torch.linspace(-1, 1, config["grid_size"])
    y, x = torch.meshgrid(axis, axis, indexing="ij")
    grid = torch.stack((x, y), dim=-1)
    if arrays["grid"].shape != tuple(grid.shape) or not np.allclose(arrays["grid"], grid.numpy(), rtol=0, atol=1e-6):
        raise ValueError("The model requires a uniform [-1,1]^2 grid with row=x2, column=x1")
    arrays = dict(arrays)
    if config["field"] == "original":
        speed = (2 * x.square() + 1).numpy()
        if not all(np.allclose(arrays["velocity"][start:start + 128], speed, atol=1e-6, rtol=1e-6)
                   for start in range(0, len(arrays["velocity"]), 128)):
            raise ValueError("E1 original data must use F=2*x1**2+1")
        arrays["velocity"] = np.broadcast_to(speed, arrays["velocity"].shape).copy()
    elif config["field"] == "quartic_normalized":
        speed = (1 + (2 * x.square() + 4 * y.pow(4)) / 6).numpy()
        if not all(np.allclose(arrays["velocity"][start:start + 128], speed, atol=1e-6, rtol=1e-6)
                   for start in range(0, len(arrays["velocity"]), 128)):
            raise ValueError("Quartic data must use F=1+(2*x1**2+4*x2**4)/6")
    return arrays, grid


def save_checkpoint(path, payload):
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


class Configurations(Dataset):
    def __init__(self, arrays, start, count):
        self.arrays, self.start, self.count = arrays, start, count

    def __len__(self):
        return self.count

    def __getitem__(self, index):
        index += self.start
        return {key: torch.from_numpy(self.arrays[key][index])
                for key in ("velocity", "sources", "mask", "target")}


def predict(model, batch, grid, device, start=0, stop=None):
    return model(*(batch[key][start:stop].to(device)
                   for key in ("velocity", "sources", "mask")), grid=grid)


def objective(prediction, velocity, spacing, config):
    return physics_loss(prediction, velocity, spacing,
                        separate_reductions=config.get("field") == "quartic_normalized")


@torch.no_grad()
def evaluate(model, dataset, grid, device, config, *, selection=False):
    """Selection retains each run's original aggregation; final metrics weight samples."""
    batch_size = int(config["validation_batch_size"] if selection
                     else config.get("evaluation_batch_size", 4))
    microbatch = int(config["validation_microbatch"] if selection else batch_size)
    loader = DataLoader(dataset, batch_size=batch_size,
                        shuffle=bool(config.get("validation_shuffle", False)) if selection else False)
    model.eval()
    # Use the analytical spacing used by the original training code, avoiding
    # subtraction roundoff from the float32 grid.
    spacing = 2.0 / (grid.shape[0] - 1)
    loss_sum = relative_sum = denominator = 0.0
    batch_mean = selection and config.get("validation_aggregation") == "batch_mean"
    for batch in loader:
        count = len(batch["velocity"])
        batch_loss = batch_relative = 0.0
        for start in range(0, count, microbatch):
            stop = min(start + microbatch, count)
            prediction = predict(model, batch, grid, device, start, stop)
            velocity = batch["velocity"][start:stop].to(device)
            target = batch["target"][start:stop].to(device)
            # FMM targets are diagnostics only; this function has no gradients.
            loss = objective(prediction, velocity, spacing, config)
            relative = ((prediction - target).flatten(1).norm(dim=1)
                        / target.flatten(1).norm(dim=1).clamp_min(1e-12)).mean()
            weight = (stop - start) / count
            batch_loss += float(loss) * weight
            batch_relative += float(relative) * weight
        weight = 1 if batch_mean else count
        loss_sum += batch_loss * weight
        relative_sum += batch_relative * weight
        denominator += weight
    return {"physics_loss": loss_sum / denominator,
            "relative_l2": relative_sum / denominator,
            "count": len(dataset)}


def train(config, arrays, output, device, *, resume=None, model_class=LENO):
    output = Path(output)
    if not resume and output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {output}; use --resume or another output")
    output.mkdir(parents=True, exist_ok=True)
    device = torch.device(device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    seed = int(config["seed"])
    seed_everything(seed)
    model = model_class(**{key: config[key] for key in MODEL_KEYS if key in config}).to(device)
    # The original trainer resets the RNG after model construction.
    seed_everything(seed)
    arrays, grid = prepare_arrays(arrays, config)
    grid = grid.to(device)
    spacing = 2.0 / (config["grid_size"] - 1)
    train_data = Configurations(arrays, 0, config["n_train"])
    validation_data = Configurations(arrays, config["n_train"], config["n_validation"])
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(train_data, batch_size=config["batch_size"], shuffle=True,
                        generator=generator, num_workers=0)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"],
                                 betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)
    state = {"epoch": 0, "best_train_loss": None, "plateau_epochs": 0,
             "best_validation_loss": None, "best_epoch": None, "stop_reason": None}
    best_weights = None
    if resume:
        saved = torch.load(resume, map_location="cpu", weights_only=True)
        prior = saved["config"]
        # Epoch budget, device, and memory chunk sizes can change on resume;
        # the dataset and optimization/model settings must remain the same.
        fixed = MODEL_KEYS[:-1] + ("data_sha256", "seed", "n_train", "n_validation",
                                  "lr", "batch_size", "field", "validation_batch_size",
                                  "validation_shuffle", "validation_aggregation",
                                  "min_epochs", "patience", "early_stopping_threshold")
        for key in fixed:
            if prior.get(key) != config.get(key):
                raise ValueError(f"Resume changes {key}: {prior.get(key)} -> {config.get(key)}")
        model.load_state_dict(saved["model_state_dict"])
        optimizer.load_state_dict(saved["optimizer_state_dict"])
        state = saved["state"]
        best_weights = saved["best_model_state_dict"]
        torch.set_rng_state(saved["rng_state"])
        generator.set_state(saved["loader_rng_state"])
        if device.type == "cuda" and "cuda_rng_state" in saved:
            torch.cuda.set_rng_state(saved["cuda_rng_state"], device)
        if config["epochs"] <= state["epoch"]:
            raise ValueError("--epochs must exceed the completed epoch when resuming")
        state["stop_reason"] = None
        del saved
    config["real_parameters"] = real_parameter_count(model)
    (output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    fields = ("epoch", "train_physics_loss", "validation_physics_loss", "validation_relative_l2")
    history = output / "history.csv"
    if not history.exists():
        with history.open("w", newline="") as stream:
            csv.DictWriter(stream, fields).writeheader()
    elif resume:
        with history.open(newline="") as stream:
            retained = [row for row in csv.DictReader(stream) if int(row["epoch"]) <= state["epoch"]]
        with history.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fields)
            writer.writeheader()
            writer.writerows(retained)

    def checkpoint():
        payload = {"config": config, "state": dict(state),
                   "model_state_dict": model.state_dict(),
                   "optimizer_state_dict": optimizer.state_dict(),
                   "best_model_state_dict": best_weights,
                   "rng_state": torch.get_rng_state(), "loader_rng_state": generator.get_state()}
        if device.type == "cuda":
            payload["cuda_rng_state"] = torch.cuda.get_rng_state(device)
        save_checkpoint(output / "last.pt", payload)

    for epoch in range(state["epoch"] + 1, int(config["epochs"]) + 1):
        model.train()
        total_loss = seen = 0
        for batch in loader:
            count = len(batch["velocity"])
            optimizer.zero_grad(set_to_none=True)
            batch_loss = 0.0
            for start in range(0, count, config["microbatch"]):
                stop = min(start + config["microbatch"], count)
                prediction = predict(model, batch, grid, device, start, stop)
                loss = objective(prediction, batch["velocity"][start:stop].to(device), spacing, config)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Nonfinite training loss in epoch {epoch}")
                weight = (stop - start) / count
                (loss * weight).backward()
                batch_loss += loss.detach().item() * weight
            optimizer.step()
            total_loss += batch_loss * count
            seen += count
        train_loss = total_loss / seen
        best_train = state["best_train_loss"]
        if best_train is None or train_loss < best_train * (1 - config["early_stopping_threshold"]):
            state["best_train_loss"] = train_loss
            state["plateau_epochs"] = 0
        else:
            state["plateau_epochs"] += 1
        validation = evaluate(model, validation_data, grid, device, config, selection=True)
        if not math.isfinite(validation["physics_loss"]):
            raise FloatingPointError(f"Nonfinite validation loss in epoch {epoch}")
        if state["best_validation_loss"] is None or validation["physics_loss"] < state["best_validation_loss"]:
            state["best_validation_loss"] = validation["physics_loss"]
            state["best_epoch"] = epoch
            best_weights = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        state["epoch"] = epoch
        if config["patience"] and epoch >= config["min_epochs"] and state["plateau_epochs"] >= config["patience"]:
            state["stop_reason"] = "training-loss plateau"
        elif epoch == config["epochs"]:
            state["stop_reason"] = "epoch cap"
        row = dict(epoch=epoch, train_physics_loss=train_loss,
                   validation_physics_loss=validation["physics_loss"],
                   validation_relative_l2=validation["relative_l2"])
        with history.open("a", newline="") as stream:
            csv.DictWriter(stream, fields).writerow(row)
        print(json.dumps(row), flush=True)
        if epoch % config.get("save_every", 100) == 0 or state["stop_reason"]:
            checkpoint()
        if state["stop_reason"]:
            break
    save_checkpoint(output / "model.pt", {"config": config, "state": dict(state),
                                           "model_state_dict": best_weights})
    model.load_state_dict(best_weights)
    metrics = evaluate(model, validation_data, grid, device, config)
    metrics.update(selected_epoch=state["best_epoch"], completed_epochs=state["epoch"],
                   stop_reason=state["stop_reason"], smoke_test=config.get("smoke_test", False),
                   split="held-out (used for checkpoint selection)")
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics, indent=2), flush=True)
    return metrics


def main(experiment, model_class=LENO):
    default = "surface" if experiment == "E3" else "points"
    parser = argparse.ArgumentParser(description=f"Train the main {experiment} LENO model with physics loss only.")
    parser.add_argument("--config", type=Path, default=ROOT / experiment / "configs" / f"{default}.json")
    parser.add_argument("--data", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--microbatch", type=int, help="Memory chunk size; keeps the effective optimizer batch unchanged")
    parser.add_argument("--resume", type=Path, help="Resume an epoch-boundary last.pt checkpoint")
    parser.add_argument("--activation-checkpointing", action="store_true")
    parser.add_argument("--smoke-test", action="store_true", help="One epoch with a tiny model and the supplied dataset; not a paper result")
    parser.add_argument("--threads", type=int, default=4, help="PyTorch CPU threads")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    torch.set_num_threads(args.threads)
    config = json.loads(args.config.read_text())
    if not config["setting"].startswith(experiment):
        parser.error(f"Use a {experiment} config with this entrypoint")
    data_path = args.data or ROOT / config["data"]
    arrays = load_arrays(data_path)
    if args.smoke_test:
        config.update(smoke_test=True, grid_size=arrays["velocity"].shape[-1],
                      n_train=arrays["train_count"], n_validation=len(arrays["velocity"]) - arrays["train_count"],
                      width=8, modes=4, latent_dim=8, trunk_width=8, n_layers=1,
                      epochs=1, batch_size=2, microbatch=1, validation_batch_size=2,
                      validation_microbatch=1, evaluation_batch_size=1, min_epochs=0, patience=0)
    if args.epochs is not None:
        config["epochs"] = args.epochs
    if args.microbatch is not None:
        config["microbatch"] = args.microbatch
        config["validation_microbatch"] = args.microbatch
        config["evaluation_batch_size"] = min(config.get("evaluation_batch_size", args.microbatch), args.microbatch)
    config["activation_checkpointing"] = args.activation_checkpointing
    if (config.get("checkpoint_selection", "best_validation") != "best_validation"
            or config.get("evaluate_every", 1) != 1
            or config.get("smooth_l1_beta", 1.0) != 1.0
            or config.get("godunov_eps", 1e-12) != 1e-12):
        parser.error("Main experiments require validation every epoch, best-validation selection, beta=1 and eps=1e-12")
    for key in ("epochs", "batch_size", "microbatch", "validation_batch_size", "validation_microbatch",
                "evaluation_batch_size", "n_train", "n_validation"):
        if int(config[key]) < 1:
            parser.error(f"{key} must be positive")
    if config["n_train"] != arrays["train_count"]:
        parser.error("Dataset training split differs from the config; regenerate with the matching --train-count")
    if config["n_train"] + config["n_validation"] > len(arrays["velocity"]):
        parser.error("Dataset is too small for this configuration; use --smoke-test for a small diagnostic run")
    if args.smoke_test and config["n_train"] + config["n_validation"] > 64:
        parser.error("Use a small dataset (at most 64 configurations) for --smoke-test")
    if arrays["velocity"].shape[1:] != (config["grid_size"], config["grid_size"]):
        parser.error("Dataset grid does not match the training configuration")
    if arrays["sources"].shape[1] != config["n_sources"]:
        parser.error("Dataset source count does not match the training configuration")
    config.update(data=str(data_path.resolve()), data_sha256=file_hash(data_path))
    output = args.output or ROOT / "runs" / (Path(config["data"]).stem + ("_smoke" if args.smoke_test else ""))
    train(config, arrays, output, args.device, resume=args.resume, model_class=model_class)
