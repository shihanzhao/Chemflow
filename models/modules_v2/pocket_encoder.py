import torch
import torch.nn as nn

from .rbf import GaussianRBF


class PocketAttnBlock(nn.Module):
    """Self-attn with per-head additive distance bias + FFN. Distance is
    SE(3)-invariant, so the entire block is invariant on scalar features.
    """

    def __init__(self, d: int = 256, n_heads: int = 8, ffn_mult: int = 4, dropout: float = 0.0):
        super().__init__()
        assert d % n_heads == 0
        self.d, self.h, self.dh = d, n_heads, d // n_heads
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)
        self.norm1 = nn.LayerNorm(d)
        self.norm2 = nn.LayerNorm(d)
        self.ffn = nn.Sequential(
            nn.Linear(d, ffn_mult * d), nn.GELU(), nn.Linear(ffn_mult * d, d)
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, dist_bias: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        B, N, d = x.shape
        H, dh = self.h, self.dh

        h = self.norm1(x)
        qkv = self.qkv(h).reshape(B, N, 3, H, dh).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (q @ k.transpose(-2, -1)) / (dh ** 0.5)
        attn = attn + dist_bias.permute(0, 3, 1, 2)
        attn = attn.masked_fill((~mask).unsqueeze(1).unsqueeze(2), -1e4)
        attn = torch.softmax(attn, dim=-1)
        attn = self.dropout(attn)
        y = (attn @ v).transpose(1, 2).reshape(B, N, d)
        x = x + self.out(y)
        x = x + self.ffn(self.norm2(x))
        return x


class PocketEncoder(nn.Module):
    """Spec §3.2: 6-layer transformer with distance RBF bias.

    Input vec layout: element(5) + residue(20) + backbone(1) + pharm(7) = 33.
    """

    def __init__(
        self,
        d: int = 256,
        n_layers: int = 6,
        n_heads: int = 8,
        n_element: int = 5,
        n_residue: int = 20,
        n_pharm: int = 7,
        num_rbf: int = 16,
        cutoff: float = 10.0,
    ):
        super().__init__()
        self.in_dim = n_element + n_residue + 1 + n_pharm
        self.input_proj = nn.Linear(self.in_dim, d)
        self.rbf = GaussianRBF(num_rbf=num_rbf, cutoff=cutoff)
        self.dist_proj = nn.Linear(num_rbf, n_heads)
        self.layers = nn.ModuleList([PocketAttnBlock(d, n_heads) for _ in range(n_layers)])
        self.norm_out = nn.LayerNorm(d)

    def forward(self, feat: torch.Tensor, xyz: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        x = self.input_proj(feat)
        d_ij = torch.cdist(xyz, xyz)
        dist_bias = self.dist_proj(self.rbf(d_ij))
        for layer in self.layers:
            x = layer(x, dist_bias, mask)
        return self.norm_out(x)
