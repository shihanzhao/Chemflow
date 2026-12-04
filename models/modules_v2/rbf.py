import torch
import torch.nn as nn


class GaussianRBF(nn.Module):
    """Expand a distance into num_rbf-dim Gaussian basis (SE(3)-invariant)."""

    def __init__(self, num_rbf: int = 16, cutoff: float = 10.0):
        super().__init__()
        mu = torch.linspace(0.0, cutoff, num_rbf)
        self.register_buffer("mu", mu)
        self.sigma = cutoff / num_rbf
        self.num_rbf = num_rbf
        self.cutoff = cutoff

    def forward(self, dist: torch.Tensor) -> torch.Tensor:
        diff = dist.unsqueeze(-1) - self.mu
        return torch.exp(-0.5 * (diff / self.sigma) ** 2)
