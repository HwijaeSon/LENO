"""Checks for the published source geometry, media, and portable data format."""
from argparse import Namespace
from contextlib import redirect_stdout
import io
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common.data import generate_synthetic, import_dataset, load_arrays


class DataTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)

    def generate(self, setting, geometry="points", field="original"):
        args = Namespace(count=4, train_count=2, grid=70, seed=20261214,
                         geometry=geometry, field=field, source_data=None,
                         output=self.root / f"{setting}_{geometry}_{field}.npz")
        with redirect_stdout(io.StringIO()):
            generate_synthetic(args, setting)
        return args, load_arrays(args.output)

    def test_original_and_normalized_quartic_fields(self):
        for field in ("original", "quartic"):
            with self.subTest(field=field):
                _, data = self.generate("E1", field=field)
                x, y = data["grid"][..., 0], data["grid"][..., 1]
                expected = 1 + 2 * x**2 if field == "original" else 1 + (2 * x**2 + 4 * y**4) / 6
                np.testing.assert_allclose(data["velocity"], np.broadcast_to(expected, (4, 70, 70)),
                                           rtol=2e-7, atol=2e-7)
                self.assertGreaterEqual(float(data["velocity"].min()), 1.0)
                self.assertLessEqual(float(data["velocity"].max()), 3.0 if field == "original" else 2.0)
                if field == "quartic":
                    self.assertGreater(float(np.ptp(data["velocity"][0, :, 35])), 0.5)
                    self.assertGreater(float(np.ptp(data["velocity"][0, 35, :])), 0.25)
                self.assertTrue(np.isfinite(data["target"]).all())
                self.assertTrue((data["target"] >= 0).all())

    def test_point_coordinate_order_and_e2_source_region(self):
        _, data = self.generate("E2")
        sources, grid = data["sources"], data["grid"]
        self.assertTrue((sources[..., 1] > 0).all())
        self.assertTrue(np.all(np.diff(grid[0, :, 0]) > 0))
        self.assertTrue(np.all(np.diff(grid[:, 0, 1]) > 0))
        for coords, speed in zip(sources, data["velocity"]):
            columns, rows = np.rint((coords + 1) * 69 / 2).astype(int).T
            np.testing.assert_array_equal(grid[rows, columns], coords)
            self.assertEqual(len(set(zip(rows, columns))), 3)
            lower, upper = speed[grid[..., 1] <= 0], speed[grid[..., 1] > 0]
            self.assertEqual(float(np.ptp(lower)), 0.0)
            self.assertEqual(float(np.ptp(upper)), 0.0)
            self.assertTrue(1.0 <= lower[0] <= 1.5)
            self.assertTrue(0.5 <= upper[0] <= 1.0)

    def test_legacy_npz_conversion_preserves_arrays_and_rejects_wrong_field(self):
        args, original = self.generate("E1", field="quartic")
        legacy = self.root / "legacy.npz"
        np.savez_compressed(legacy, speed=original["velocity"][:, None],
                            coords=original["sources"], coord_mask=original["mask"],
                            solution=original["target"], train_count=np.int64(2),
                            mask=np.zeros_like(original["target"], dtype=bool))
        args.source_data = legacy
        args.output = self.root / "converted.npz"
        with redirect_stdout(io.StringIO()):
            import_dataset(args, "E1", "points", "quartic")
        converted = load_arrays(args.output)
        for key in ("velocity", "sources", "mask", "target", "grid"):
            np.testing.assert_array_equal(converted[key], original[key])
        self.assertEqual(converted["train_count"], 2)
        with self.assertRaises(FileExistsError):
            import_dataset(args, "E1", "points", "quartic")
        args.output = self.root / "wrong_field.npz"
        with self.assertRaisesRegex(ValueError, "do not match --field"):
            import_dataset(args, "E1", "points", "original")
        self.assertFalse(args.output.exists())

    def test_e3_local_arrays_normalization_and_surface_source(self):
        # These temporary random arrays exercise I/O; they are not OpenFWI data.
        raw_root = self.root / "raw"
        rng = np.random.default_rng(791)
        for family in ("CurveVel_A", "Style_A"):
            folder = raw_root / family
            folder.mkdir(parents=True)
            raw = rng.uniform(1500, 4500, (4, 1, 70, 70)).astype(np.float32)
            np.save(folder / "model1.npy", raw)
        output = self.root / "surface.npz"
        subprocess.run([sys.executable, str(ROOT / "E3" / "generate_data.py"),
                        "--raw-root", str(raw_root), "--count", "4", "--train-count", "2",
                        "--grid", "70", "--output", str(output)],
                       check=True, capture_output=True, text=True)
        data = load_arrays(output)
        np.testing.assert_array_equal(data["sources"][:, 0, 1], np.ones(4))
        self.assertGreaterEqual(float(data["velocity"].min()), 0.5)
        self.assertLessEqual(float(data["velocity"].max()), 2.0)
        self.assertTrue(np.isfinite(data["target"]).all())
        self.assertTrue((data["target"] >= 0).all())
        for index, record in enumerate(data["metadata"]["samples"]):
            raw = np.load(raw_root / record["file"])[record["index"], 0]
            expected = 0.5 + 1.5 * ((raw - raw.min()) / (raw.max() - raw.min() + 1e-8))
            np.testing.assert_array_equal(data["velocity"][index], expected)
            col = record["source_column"]
            self.assertTrue(2 <= col < 68)
            np.testing.assert_array_equal(data["sources"][index, 0], data["grid"][-1, col])
            self.assertEqual(float(data["target"][index, -1, col]), 0.0)


if __name__ == "__main__":
    unittest.main()
