"""Run from the repository root: python -m unittest discover -s tests -v."""
import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

from common.model import LENO
from common.physics import godunov_gradient, physics_loss


class GodunovTests(unittest.TestCase):
    @staticmethod
    def direct_ghost_norm(u, row_spacing, column_spacing, eps=1e-12):
        padded = F.pad(u, (1, 1, 1, 1), value=float("inf"))
        row_slopes = torch.stack(((u - padded[:, :-2, 1:-1]) / row_spacing,
                                  (u - padded[:, 2:, 1:-1]) / row_spacing,
                                  torch.zeros_like(u)))
        col_slopes = torch.stack(((u - padded[:, 1:-1, :-2]) / column_spacing,
                                  (u - padded[:, 1:-1, 2:]) / column_spacing,
                                  torch.zeros_like(u)))
        return torch.sqrt(row_slopes.amax(0).square()
                          + col_slopes.amax(0).square() + eps)

    def test_infinity_ghosts_and_loss_include_boundary_nodes(self):
        # Asymmetric values exercise different directions at corners and edges.
        u = torch.tensor([[[0., 2., 1., 4.], [3., 1., 5., 2.], [2., 6., 0., 3.]]],
                         dtype=torch.float64, requires_grad=True)
        velocity = torch.linspace(1., 2., 12, dtype=u.dtype).reshape_as(u)
        actual = godunov_gradient(u, .25, .4)[2]
        expected = self.direct_ghost_norm(u, .25, .4)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

        reference_residual = velocity * self.direct_ghost_norm(u, .25, .25) - 1
        expected_loss = (reference_residual.square() + F.smooth_l1_loss(
            reference_residual, torch.zeros_like(reference_residual),
            beta=1., reduction="none")).mean()
        loss = physics_loss(u, velocity, .25)
        torch.testing.assert_close(loss, expected_loss, rtol=0, atol=0)
        loss.backward()
        self.assertTrue(torch.isfinite(u.grad).all())

    def test_increasing_field_does_not_copy_missing_boundary_slope(self):
        u = torch.tensor([[[0., 1., 2.], [0., 1., 2.], [0., 1., 2.]]])
        norm = godunov_gradient(u, 1., eps=0)[2]
        expected = torch.tensor([[[0., 1., 1.], [0., 1., 1.], [0., 1., 1.]]])
        torch.testing.assert_close(norm, expected, rtol=0, atol=0)


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original_threads = torch.get_num_threads()
        torch.set_num_threads(2)
        torch.manual_seed(1729)
        cls.model = LENO(grid_size=70, n_sources=3, width=4, modes=2,
                         latent_dim=8, trunk_width=4).eval()
        cls.velocity = torch.ones(1, 70, 70)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.original_threads)

    def test_nonnegative_prediction_and_exact_grid_source_values(self):
        nodes = [(0, 0), (13, 47), (69, 69)]
        sources = torch.stack([self.model.grid[row, col] for row, col in nodes])[None]
        with torch.no_grad():
            prediction = self.model(self.velocity, sources)
        self.assertEqual(tuple(prediction.shape), (1, 70, 70))
        self.assertTrue(torch.isfinite(prediction).all())
        self.assertTrue((prediction >= 0).all())
        for row, col in nodes:
            self.assertEqual(prediction[0, row, col].item(), 0.)

    def test_padded_sources_do_not_create_extra_zero_sources(self):
        sources = self.model.grid[[20, 0, 69], [30, 0, 69]][None]
        mask = torch.tensor([[True, False, False]])
        # Constant corrections isolate the distance envelope from learned weights.
        raw = torch.zeros(1, 3, 70, 70)
        with patch.object(self.model, "raw_candidates", return_value=raw):
            prediction = self.model(self.velocity, sources, mask)
        valid_distance = torch.linalg.vector_norm(self.model.grid - sources[0, 0], dim=-1)
        expected = F.softplus(torch.tensor(0.)) * valid_distance
        torch.testing.assert_close(prediction[0], expected, rtol=0, atol=0)
        self.assertGreater(prediction[0, 0, 0].item(), 0.)
        self.assertGreater(prediction[0, 69, 69].item(), 0.)

    def test_coordinate_order_is_x1_columns_x2_rows(self):
        row, col = 7, 49
        axis = torch.linspace(-1, 1, 70)
        source = torch.tensor([axis[col], axis[row]])
        sources = source[None, None].expand(1, 3, 2)
        captured = {}

        def capture(distances, features):
            captured.update(distances=distances, features=features)
            return torch.zeros_like(distances)

        with patch.object(self.model, "raw_candidates", side_effect=capture):
            prediction = self.model(self.velocity, sources)
        distances, features = captured["distances"], captured["features"]
        self.assertEqual(distances[0, 0, row, col].item(), 0.)
        self.assertGreater(distances[0, 0, col, row].item(), 0.)
        torch.testing.assert_close(features[0, :, :, 0], axis[None].expand(70, 70))
        torch.testing.assert_close(features[0, :, :, 1], axis[:, None].expand(70, 70))
        self.assertEqual(prediction[0, row, col].item(), 0.)
        self.assertGreater(prediction[0, col, row].item(), 0.)


if __name__ == "__main__":
    unittest.main()
