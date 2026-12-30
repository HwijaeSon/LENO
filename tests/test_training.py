"""Small CPU checks for resume fidelity and physics-only optimization."""
import contextlib
import csv
import io
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from common.data import make_grid
from common.training import train


class TrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        rng = np.random.default_rng(9)
        self.arrays = {
            "velocity": np.ones((9, 70, 70), dtype=np.float32),
            "sources": rng.uniform(-1, 1, (9, 3, 2)).astype(np.float32),
            "mask": np.ones((9, 3), dtype=bool),
            "target": np.ones((9, 70, 70), dtype=np.float32),
            "grid": make_grid(70).astype(np.float32),
            "train_count": 5,
            "metadata": {},
        }
        self.config = {
            "seed": 1729, "grid_size": 70, "n_sources": 3,
            "width": 4, "modes": 2, "latent_dim": 8,
            "trunk_width": 4, "n_layers": 1,
            "n_train": 5, "n_validation": 4, "lr": 1e-3,
            "epochs": 2, "batch_size": 3, "microbatch": 2,
            "validation_batch_size": 3, "validation_microbatch": 2,
            "validation_shuffle": True, "validation_aggregation": "batch_mean",
            "evaluation_batch_size": 2, "field": "piecewise",
            "early_stopping_threshold": 1e-3, "patience": 0,
            "min_epochs": 0, "save_every": 1,
            "checkpoint_selection": "best_validation",
            "data_sha256": "synthetic-test-data",
        }

    def run_training(self, name, *, epochs=2, arrays=None, resume=None):
        config = dict(self.config, epochs=epochs)
        output = self.root / name
        with contextlib.redirect_stdout(io.StringIO()):
            metrics = train(config, self.arrays if arrays is None else arrays,
                            output, "cpu", resume=resume)
        saved = torch.load(output / "last.pt", map_location="cpu", weights_only=True)
        with (output / "history.csv").open(newline="") as stream:
            history = list(csv.DictReader(stream))
        return saved, metrics, history

    def assert_same_optimization(self, first, second):
        for field in ("model_state_dict", "best_model_state_dict"):
            self.assertEqual(first[field].keys(), second[field].keys())
            for key in first[field]:
                self.assertTrue(torch.equal(first[field][key], second[field][key]), key)
        self.assertEqual(first["state"], second["state"])
        for field in ("rng_state", "loader_rng_state"):
            self.assertTrue(torch.equal(first[field], second[field]), field)

    def test_epoch_boundary_resume_matches_uninterrupted_training(self):
        full, full_metrics, full_history = self.run_training("full")
        self.run_training("resumed", epochs=1)
        resumed, resumed_metrics, resumed_history = self.run_training(
            "resumed", resume=self.root / "resumed" / "last.pt")
        self.assert_same_optimization(full, resumed)
        self.assertEqual(full_metrics, resumed_metrics)
        self.assertEqual(full_history, resumed_history)

    def test_reference_targets_do_not_affect_training_or_selection(self):
        first, first_metrics, first_history = self.run_training("original_targets")
        arrays = dict(self.arrays, target=self.arrays["target"] * 7)
        second, second_metrics, second_history = self.run_training(
            "changed_targets", arrays=arrays)
        self.assert_same_optimization(first, second)
        self.assertEqual(first_metrics["physics_loss"], second_metrics["physics_loss"])
        self.assertEqual(first_metrics["selected_epoch"], second_metrics["selected_epoch"])
        self.assertNotEqual(first_metrics["relative_l2"], second_metrics["relative_l2"])
        for left, right in zip(first_history, second_history):
            for key in ("epoch", "train_physics_loss", "validation_physics_loss"):
                self.assertEqual(left[key], right[key])
            self.assertNotEqual(left["validation_relative_l2"], right["validation_relative_l2"])


if __name__ == "__main__":
    unittest.main()
