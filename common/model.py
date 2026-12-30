"""The distance-stack CNN, DeepONet lift, and Fourier lower-envelope model."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class SpectralConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, modes1, modes2):
        super().__init__()
        self.out_channels = out_channels
        self.modes1, self.modes2 = modes1, modes2
        scale = 1 / (in_channels * out_channels)
        shape = (in_channels, out_channels, modes1, modes2)
        self.weights1 = nn.Parameter(scale * torch.randn(*shape, dtype=torch.cfloat))
        self.weights2 = nn.Parameter(scale * torch.randn(*shape, dtype=torch.cfloat))

    def forward(self, x):
        batch, _, height, width = x.shape
        if 2 * self.modes1 > height or self.modes2 > width // 2 + 1:
            raise ValueError("Fourier modes exceed the nonoverlapping grid frequencies")
        transformed = torch.fft.rfft2(x)
        output = torch.zeros(batch, self.out_channels, height, width // 2 + 1,
                             dtype=transformed.dtype, device=x.device)
        output[:, :, :self.modes1, :self.modes2] = torch.einsum(
            "bixy,ioxy->boxy", transformed[:, :, :self.modes1, :self.modes2],
            self.weights1)
        output[:, :, -self.modes1:, :self.modes2] = torch.einsum(
            "bixy,ioxy->boxy", transformed[:, :, -self.modes1:, :self.modes2],
            self.weights2)
        return torch.fft.irfft2(output, s=(height, width))


class FNOBlock2d(nn.Module):
    def __init__(self, width, modes):
        super().__init__()
        self.spec_conv = SpectralConv2d(width, width, modes, modes)
        self.w = nn.Conv2d(width, width, 1)
        self.act = nn.GELU()

    def forward(self, x):
        return self.act(self.spec_conv(x) + self.w(x))


class FourierOperator(nn.Module):
    def __init__(self, n_sources, width=256, modes=16, n_layers=2):
        super().__init__()
        self.input_proj = nn.Conv2d(1, width, 1)
        self.blocks = nn.ModuleList(FNOBlock2d(width, modes) for _ in range(n_layers))
        self.output_proj = nn.Sequential(nn.Conv2d(width, width, 1), nn.GELU(),
                                         nn.Conv2d(width, n_sources, 1))

    def forward(self, x):
        x = self.input_proj(x)
        for block in self.blocks:
            x = block(x)
        return self.output_proj(x)


class DistanceBranch(nn.Module):
    def __init__(self, grid_size, n_sources, latent_dim=256):
        super().__init__()
        self.conv1 = nn.Conv2d(n_sources, 6, 3)
        self.pool = nn.MaxPool2d(3, 3)
        self.conv2 = nn.Conv2d(6, 16, 3)
        self.conv3 = nn.Conv2d(16, 32, 3)
        spatial = grid_size
        for _ in range(3):
            spatial = (spatial - 2) // 3
        if spatial < 1:
            raise ValueError("The CNN requires at least 53 grid nodes per axis")
        self.fc1 = nn.Linear(32 * spatial * spatial, 128)
        self.fc2 = nn.Linear(128, latent_dim)

    def forward(self, distances):
        x = self.pool(F.gelu(self.conv1(distances)))
        x = self.pool(F.gelu(self.conv2(x)))
        x = self.pool(F.gelu(self.conv3(x)))
        return self.fc2(F.gelu(self.fc1(x.flatten(1))))


class FeatureTrunk(nn.Module):
    def __init__(self, latent_dim=256, width=32):
        super().__init__()
        sizes = [4] + [width] * 4 + [latent_dim]
        self.layers = nn.ModuleList(nn.Linear(a, b) for a, b in zip(sizes[:-1], sizes[1:]))
        for layer in self.layers:
            nn.init.xavier_uniform_(layer.weight)
        self.act = nn.ReLU()

    def forward(self, features):
        for layer in self.layers[:-1]:
            features = self.act(layer(features))
        return self.layers[-1](features)


class LENO(nn.Module):
    """Predict nonnegative travel times on the uniform square grid.

    ``forward(velocity, sources, source_mask=None, grid=None)`` accepts velocity
    ``(B,H,W)``, source coordinates ``(B,K,2)``, and an optional Boolean validity
    mask ``(B,K)``. Coordinates are ordered ``(x1,x2)``; grid columns vary in x1
    and rows in x2. The optional grid has shape ``(H,W,2)``. By default the grid
    spans [-1,1]^2. The output has shape ``(B,H,W)``.

    A fixed number K of source slots is required. Padded coordinates are retained
    in the CNN input exactly as in the experiments; their distance factors are
    replaced by the original 1e6 sentinel only in the final lower envelope.
    """
    def __init__(self, grid_size=100, n_sources=3, latent_dim=256, trunk_width=32,
                 width=256, modes=16, n_layers=2, activation_checkpointing=False):
        super().__init__()
        self.grid_size, self.n_sources = grid_size, n_sources
        self.latent_dim = latent_dim
        self.activation_checkpointing = activation_checkpointing
        # Module names and initialization order match the experiment checkpoints.
        self.branch = DistanceBranch(grid_size, n_sources, latent_dim)
        self.trunk_u = FeatureTrunk(latent_dim, trunk_width)
        self.fno = FourierOperator(n_sources, width, modes, n_layers)
        axis = torch.linspace(-1, 1, grid_size)
        y, x = torch.meshgrid(axis, axis, indexing="ij")
        self.register_buffer("grid", torch.stack((x, y), dim=-1), persistent=False)

    def raw_candidates(self, distances, features):
        """Return K unconstrained output channels before the envelope transform."""
        batch, _, height, width = distances.shape
        branch = self.branch(distances).reshape(batch, self.latent_dim)
        checkpoint_active = (self.activation_checkpointing and self.training
                             and torch.is_grad_enabled())
        if checkpoint_active:
            from torch.utils.checkpoint import checkpoint
            trunk = checkpoint(self.trunk_u, features, use_reentrant=False)
        else:
            trunk = self.trunk_u(features)
        trunk = trunk.reshape(batch, -1, self.latent_dim)
        lifted = torch.einsum("bp,bnp->bn", branch, trunk)
        lifted = lifted.reshape(batch, 1, height, width)
        if checkpoint_active:
            x = self.fno.input_proj(lifted)
            for block in self.fno.blocks:
                x = checkpoint(block, x, use_reentrant=False)
            return checkpoint(self.fno.output_proj, x, use_reentrant=False)
        return self.fno(lifted)

    def forward(self, velocity, sources, source_mask=None, grid=None):
        if velocity.ndim != 3 or velocity.shape[-2:] != (self.grid_size, self.grid_size):
            raise ValueError("velocity must have shape (B, grid_size, grid_size)")
        batch, height, width = velocity.shape
        if sources.shape != (batch, self.n_sources, 2):
            raise ValueError("sources must have shape (B, n_sources, 2)")
        if source_mask is None:
            source_mask = torch.ones(sources.shape[:2], dtype=torch.bool, device=sources.device)
        if source_mask.shape != sources.shape[:2] or source_mask.dtype != torch.bool:
            raise ValueError("source_mask must be Boolean with shape (B, n_sources)")
        grid = self.grid if grid is None else grid
        if grid.shape != (height, width, 2):
            raise ValueError("grid must have shape (grid_size, grid_size, 2)")
        distances = torch.linalg.vector_norm(
            grid[None, None] - sources[:, :, None, None, :], dim=-1)
        features = torch.cat((grid[None].expand(batch, height, width, 2),
                              velocity[..., None], velocity.reciprocal()[..., None]), dim=-1)
        raw = self.raw_candidates(distances, features)
        masked_distances = distances.masked_fill(~source_mask[:, :, None, None], 1e6)
        return (F.softplus(raw) * masked_distances).min(dim=1).values


def real_parameter_count(model):
    """Count each complex parameter as two real scalar degrees of freedom."""
    return sum(p.numel() * (2 if p.is_complex() else 1) for p in model.parameters())
