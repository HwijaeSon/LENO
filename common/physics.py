"""Godunov physics loss with the revised +infinity ghost boundary closure."""
from __future__ import annotations

import torch
from torch.nn import functional as F


def godunov_gradient(u, dx, dy=None, eps=1e-12):
    """Return the positive upwind slopes and their Euclidean norm.

    ``u`` has shape (B,H,W). ``dx`` is the first spatial-axis spacing (rows),
    ``dy`` the second (columns); all paper runs use equal spacings. Missing
    neighbors contribute zero after the positive-part operation, exactly as
    exterior +infinity ghosts would. Physical outer-boundary nodes are retained.
    ``eps=1e-12`` is the training stabilizer inside the square root; use zero
    for the unstabilized operator in the theorem.
    """
    if u.ndim != 3 or min(u.shape[-2:]) < 2:
        raise ValueError("u must have shape (B,H,W) with at least two nodes per axis")
    dy = dx if dy is None else dy
    if dx <= 0 or dy <= 0 or eps < 0:
        raise ValueError("Grid spacings must be positive and eps nonnegative")
    xm, xp, ym, yp = (torch.zeros_like(u) for _ in range(4))
    xm[:, 1:, :] = (u[:, 1:, :] - u[:, :-1, :]) / dx
    xp[:, :-1, :] = (u[:, 1:, :] - u[:, :-1, :]) / dx
    ym[:, :, 1:] = (u[:, :, 1:] - u[:, :, :-1]) / dy
    yp[:, :, :-1] = (u[:, :, 1:] - u[:, :, :-1]) / dy
    ux = torch.maximum(xm.clamp_min(0), (-xp).clamp_min(0))
    uy = torch.maximum(ym.clamp_min(0), (-yp).clamp_min(0))
    return ux, uy, torch.sqrt(ux.square() + uy.square() + eps)


def residual_field(prediction, velocity, spacing, eps=1e-12):
    """Return F G_h[u] - 1 at every grid node, including source nodes."""
    return velocity * godunov_gradient(prediction, spacing, eps=eps)[2] - 1


def physics_loss(prediction, velocity, spacing, *, separate_reductions=False):
    """Mean squared residual plus smooth L1 (beta=1), as used for all main runs.

    The main experiments average over every node, including source nodes; only
    the separate theorem diagnostics exclude prescribed-source nodes.
    """
    if separate_reductions:
        # The added quartic runs used equivalent separate reductions.
        value = velocity * godunov_gradient(prediction, spacing)[2]
        target = torch.ones_like(value)
        return F.mse_loss(value, target) + F.smooth_l1_loss(value, target, beta=1.)
    residual = residual_field(prediction, velocity, spacing)
    pointwise = residual.square() + F.smooth_l1_loss(
        residual, torch.zeros_like(residual), reduction="none", beta=1.)
    return pointwise.mean()
