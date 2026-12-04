import math
import torch
import torch.nn as nn


class SinusoidalTimeEmb(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        self.d_model = d_model

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.d_model // 2
        scale = math.log(10000.0) / (half - 1)
        freqs = torch.exp(torch.arange(half, device=t.device, dtype=torch.float32) * -scale)
        emb = t.float().unsqueeze(-1) * freqs.unsqueeze(0)
        emb = torch.cat([emb.sin(), emb.cos()], dim=-1)
        if self.d_model % 2 == 1:
            emb = torch.nn.functional.pad(emb, (0, 1))
        return emb


class AtomEmbedding(nn.Module):
    """Spec §3.1: atom-type continuous one-hot + time embedding.

    For absorbing-state DFM (atype_mode='absorbing'), input vocabulary has an
    extra MASK token at idx = n_atom_types, so n_atom_types_in = n_atom_types + 1.
    The MASK column is zero-initialized so that an unresumed checkpoint still
    behaves like the legacy 10-class embedding on real-atom rows.
    """

    def __init__(self, d_model: int = 256, n_atom_types: int = 10,
                 n_atom_types_in: int = None):
        super().__init__()
        if n_atom_types_in is None:
            n_atom_types_in = n_atom_types
        self.n_atom_types = n_atom_types
        self.n_atom_types_in = n_atom_types_in
        self.atype_proj = nn.Linear(n_atom_types_in, d_model, bias=False)
        # ── absorbing-state friendly init: zero-out MASK column if any ─────
        with torch.no_grad():
            if n_atom_types_in > n_atom_types:
                self.atype_proj.weight[:, n_atom_types:].zero_()
        self.time_emb = SinusoidalTimeEmb(d_model)
        self.time_mlp = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )

    def forward(self, atom_type_t: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        h = self.atype_proj(atom_type_t)
        te = self.time_mlp(self.time_emb(t))
        return h + te.unsqueeze(1)
