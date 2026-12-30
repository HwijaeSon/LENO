"""E1 model; the shared implementation is common/model.py."""
from common.model import LENO as _LENO


class LENO(_LENO):
    def __init__(self, grid_size=100, n_sources=3, **kwargs):
        super().__init__(grid_size=grid_size, n_sources=n_sources, **kwargs)
