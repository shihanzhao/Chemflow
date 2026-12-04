import torch
import torch.nn as nn

from .atom_embedding import AtomEmbedding
from .pocket_encoder import PocketEncoder
from .rbf import GaussianRBF


_M_INIT = torch.tensor([
    [ 0.0,  1.0, -0.3,  0.5,  0.0, -0.2, 0.0],
    [ 1.0,  0.0, -0.3,  0.0,  0.5, -0.2, 0.0],
    [-0.3, -0.3,  1.0,  0.0,  0.0,  0.5, 0.0],
    [ 0.5,  0.0,  0.0, -1.0,  1.5,  0.0, 0.0],
    [ 0.0,  0.5,  0.0,  1.5, -1.0,  0.0, 0.0],
    [-0.2, -0.2,  0.5,  0.0,  0.0,  0.8, 0.0],
    [ 0.0,  0.0,  0.0,  0.0,  0.0,  0.0, 0.0],
])


class ChemPriorBias(nn.Module):


    def __init__(self, n_heads: int = 8, n_pharm: int = 7, num_rbf: int = 16, cutoff: float = 10.0, M_init: torch.Tensor = None):
        super().__init__()
        self.n_heads = n_heads
        self.rbf = GaussianRBF(num_rbf=num_rbf, cutoff=cutoff)
        if M_init is None:
            M_init = _M_INIT.clone()
        assert M_init.shape == (n_pharm, n_pharm)
        self.M = nn.Parameter(M_init.clone())
        self.alpha_pharm = nn.Parameter(torch.zeros(n_heads))
        self.alpha_dist = nn.Parameter(torch.zeros(n_heads, num_rbf))

    def forward(self, pharm_i: torch.Tensor, pharm_j: torch.Tensor, xyz_i: torch.Tensor, xyz_j: torch.Tensor) -> torch.Tensor:
        chem = torch.einsum("bik,kl,bjl->bij", pharm_i, self.M, pharm_j)
        chem = chem.unsqueeze(1) * self.alpha_pharm.view(1, -1, 1, 1)
        d_ij = torch.cdist(xyz_i, xyz_j)
        rbf = self.rbf(d_ij)
        geo = torch.einsum("bijd,hd->bhij", rbf, self.alpha_dist)
        return (chem + geo).clamp(-10.0, 10.0)


class LigandSelfAttn(nn.Module):
    def __init__(self, d: int = 256, n_heads: int = 8):
        super().__init__()
        assert d % n_heads == 0
        self.d, self.h, self.dh = d, n_heads, d // n_heads
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)
        self.norm = nn.LayerNorm(d)

    def forward(self, h_l: torch.Tensor, bias: torch.Tensor, mask_l: torch.Tensor) -> torch.Tensor:
        B, N, d = h_l.shape
        H, dh = self.h, self.dh
        x = self.norm(h_l)
        qkv = self.qkv(x).reshape(B, N, 3, H, dh).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (q @ k.transpose(-2, -1)) / (dh ** 0.5) + bias
        attn = attn.masked_fill((~mask_l).unsqueeze(1).unsqueeze(2), -1e4)
        attn = torch.softmax(attn, dim=-1)
        y = (attn @ v).transpose(1, 2).reshape(B, N, d)
        return h_l + self.out(y)


class CrossAttn(nn.Module):
    def __init__(self, d: int = 256, n_heads: int = 8):
        super().__init__()
        assert d % n_heads == 0
        self.d, self.h, self.dh = d, n_heads, d // n_heads
        self.norm_q = nn.LayerNorm(d)
        self.norm_kv = nn.LayerNorm(d)
        self.to_q = nn.Linear(d, d)
        self.to_kv = nn.Linear(d, 2 * d)
        self.out = nn.Linear(d, d)

    def forward(self, h_l: torch.Tensor, h_p: torch.Tensor, bias: torch.Tensor, mask_p: torch.Tensor) -> torch.Tensor:
        B, Nl, d = h_l.shape
        Np = h_p.shape[1]
        H, dh = self.h, self.dh
        q = self.to_q(self.norm_q(h_l)).reshape(B, Nl, H, dh).permute(0, 2, 1, 3)
        kv = self.to_kv(self.norm_kv(h_p)).reshape(B, Np, 2, H, dh).permute(2, 0, 3, 1, 4)
        k, v = kv[0], kv[1]
        attn = (q @ k.transpose(-2, -1)) / (dh ** 0.5) + bias
        attn = attn.masked_fill((~mask_p).unsqueeze(1).unsqueeze(2), -1e4)
        attn = torch.softmax(attn, dim=-1)
        y = (attn @ v).transpose(1, 2).reshape(B, Nl, d)
        return h_l + self.out(y)


class EquivariantCoordUpdate(nn.Module):


    def __init__(self, d: int = 256, eps: float = 1e-6, coord_scale_init: float = 3.0):
        super().__init__()
        self.eps = eps
        self.coord_scale = nn.Parameter(torch.tensor(float(coord_scale_init)))
        self.coord_scale_max = 0.0
        self.phi_ll = nn.Sequential(nn.Linear(2 * d + 1, d), nn.SiLU(), nn.Linear(d, 1))
        self.phi_lp = nn.Sequential(nn.Linear(2 * d + 1, d), nn.SiLU(), nn.Linear(d, 1))
        for m in [self.phi_ll[-1], self.phi_lp[-1]]:
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, h_l, x_l, mask_l, h_p, x_p, mask_p):
        B, Nl, d = h_l.shape
        Np = h_p.shape[1]


        h_i = h_l.unsqueeze(2).expand(-1, -1, Nl, -1)
        h_j = h_l.unsqueeze(1).expand(-1, Nl, -1, -1)
        diff_ll = x_l.unsqueeze(2) - x_l.unsqueeze(1)
        d_ll = diff_ll.norm(dim=-1, keepdim=True).clamp(min=self.eps)
        dir_ll = diff_ll / d_ll
        w_ll = torch.tanh(self.phi_ll(torch.cat([h_i, h_j, d_ll], dim=-1)))
        mask_jj = mask_l.unsqueeze(1).unsqueeze(-1).float()
        eye = torch.eye(Nl, device=x_l.device).view(1, Nl, Nl, 1)
        valid_ll = mask_jj * (1.0 - eye)
        w_ll = w_ll * valid_ll
        n_valid_ll = valid_ll.sum(dim=2).clamp(min=1.0)
        dx_ll = (w_ll * dir_ll).sum(dim=2) / n_valid_ll


        h_i2 = h_l.unsqueeze(2).expand(-1, -1, Np, -1)
        h_p2 = h_p.unsqueeze(1).expand(-1, Nl, -1, -1)
        diff_lp = x_l.unsqueeze(2) - x_p.unsqueeze(1)
        d_lp = diff_lp.norm(dim=-1, keepdim=True).clamp(min=self.eps)
        dir_lp = diff_lp / d_lp
        w_lp = torch.tanh(self.phi_lp(torch.cat([h_i2, h_p2, d_lp], dim=-1)))
        mask_pp = mask_p.unsqueeze(1).unsqueeze(-1).float()
        valid_lp = mask_pp
        w_lp = w_lp * valid_lp
        n_valid_lp = valid_lp.sum(dim=2).clamp(min=1.0)
        dx_lp = (w_lp * dir_lp).sum(dim=2) / n_valid_lp

        cs = self.coord_scale if self.coord_scale_max <= 0 else self.coord_scale.clamp(-self.coord_scale_max, self.coord_scale_max)
        dx = cs * (dx_ll + dx_lp) * mask_l.unsqueeze(-1).float()
        return x_l + dx, dx


class PharmPredictor(nn.Module):

    def __init__(self, d=256, n_heads=8, n_pharm=7, num_rbf=16, cutoff=10.0):
        super().__init__()
        self.h = n_heads
        self.dh = d // n_heads
        self.norm_q = nn.LayerNorm(d)
        self.norm_kv = nn.LayerNorm(d)
        self.to_q = nn.Linear(d, d)
        self.to_kv = nn.Linear(d, 2 * d)
        self.out = nn.Linear(d, d)
        self.rbf = GaussianRBF(num_rbf=num_rbf, cutoff=cutoff)
        self.dist_proj = nn.Linear(num_rbf, n_heads)
        self.mlp = nn.Sequential(
            nn.LayerNorm(d),
            nn.Linear(d, d),
            nn.GELU(),
            nn.Linear(d, n_pharm),
        )

    def forward(self, h_l, x_l, h_p, x_p, mask_l, mask_p):
        B, Nl, d = h_l.shape
        Np = h_p.shape[1]
        H, dh = self.h, self.dh

        d_lp = torch.cdist(x_l, x_p)
        rbf = self.rbf(d_lp)
        dist_bias = self.dist_proj(rbf).permute(0, 3, 1, 2)

        q = self.to_q(self.norm_q(h_l)).reshape(B, Nl, H, dh).permute(0, 2, 1, 3)
        kv = self.to_kv(self.norm_kv(h_p)).reshape(B, Np, 2, H, dh).permute(2, 0, 3, 1, 4)
        k, v = kv[0], kv[1]
        attn = (q @ k.transpose(-2, -1)) / (dh ** 0.5) + dist_bias
        attn = attn.masked_fill((~mask_p).unsqueeze(1).unsqueeze(2), -1e4)
        attn = torch.softmax(attn, dim=-1)
        y = (attn @ v).transpose(1, 2).reshape(B, Nl, d)
        h_pharm = h_l + self.out(y)
        return self.mlp(h_pharm)


class VelocityFieldLayer(nn.Module):


    def __init__(self, d: int = 256, n_heads: int = 8, n_pharm: int = 7, num_rbf: int = 16, cutoff: float = 10.0, ffn_mult: int = 4):
        super().__init__()
        self.chem_self  = ChemPriorBias(n_heads, n_pharm, num_rbf, cutoff)
        self.chem_cross = ChemPriorBias(n_heads, n_pharm, num_rbf, cutoff)
        self.self_attn  = LigandSelfAttn(d, n_heads)
        self.cross_attn = CrossAttn(d, n_heads)
        self.coord_upd  = EquivariantCoordUpdate(d)
        self.norm_ffn   = nn.LayerNorm(d)
        self.ffn        = nn.Sequential(nn.Linear(d, ffn_mult * d), nn.GELU(), nn.Linear(ffn_mult * d, d))

    def forward(self, h_l, x_l, p_l, mask_l, h_p, x_p, p_p, mask_p):
        h_l = self.self_attn(h_l, self.chem_self(p_l, p_l, x_l, x_l), mask_l)
        h_l = self.cross_attn(h_l, h_p, self.chem_cross(p_l, p_p, x_l, x_p), mask_p)
        x_l, _ = self.coord_upd(h_l, x_l, mask_l, h_p, x_p, mask_p)
        h_l = h_l + self.ffn(self.norm_ffn(h_l))
        return h_l, x_l


class VelocityFieldV2(nn.Module):


    def __init__(
        self,
        d: int = 256,
        n_layers: int = 12,
        n_heads: int = 8,
        n_atom_types: int = 10,
        n_atom_types_in: int = None,
        n_bond_types: int = 5,
        n_pharm: int = 7,
        num_rbf: int = 16,
        cutoff: float = 10.0,
    ):
        super().__init__()
        if n_atom_types_in is None:
            n_atom_types_in = n_atom_types + 1
        self.n_atom_types = n_atom_types
        self.n_atom_types_in = n_atom_types_in
        self.n_bond_types = n_bond_types

        self.atom_emb = AtomEmbedding(d, n_atom_types, n_atom_types_in=n_atom_types_in)
        self.pocket_encoder = PocketEncoder(
            d=d, n_heads=n_heads, n_pharm=n_pharm, num_rbf=num_rbf, cutoff=cutoff,
        )
        self.layers = nn.ModuleList([
            VelocityFieldLayer(d, n_heads, n_pharm, num_rbf, cutoff) for _ in range(n_layers)
        ])
        self.pharm_predictor = PharmPredictor(
            d=d, n_heads=n_heads, n_pharm=n_pharm, num_rbf=num_rbf, cutoff=cutoff,
        )
        self.norm_out = nn.LayerNorm(d)
        self.head_atype = nn.Linear(d, n_atom_types)
        self.bond_mlp = nn.Sequential(
            nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, n_bond_types)
        )

    def forward(self, ligand: dict, pocket: dict, t: torch.Tensor):
        x_l_init = ligand["xyz"]
        a_l = ligand["atom_type"]
        p_l = ligand["pharm"]
        m_l = ligand["mask"]

        h_p = self.pocket_encoder(pocket["feat"], pocket["xyz"], pocket["mask"])
        x_p = pocket["xyz"]
        p_p = pocket["pharm"]
        m_p = pocket["mask"]

        h_l = self.atom_emb(a_l, t)

        pharm_logits = self.pharm_predictor(h_l, x_l_init, h_p, x_p, m_l, m_p)
        pharm_soft = torch.softmax(pharm_logits, dim=-1)
        x_l = x_l_init
        for layer in self.layers:
            h_l, x_l = layer(h_l, x_l, pharm_soft, m_l, h_p, x_p, p_p, m_p)

        v_xyz = x_l - x_l_init
        h_l_out = self.norm_out(h_l)
        p_atype = self.head_atype(h_l_out)

        Nl = h_l_out.shape[1]
        h_i = h_l_out.unsqueeze(2).expand(-1, -1, Nl, -1)
        h_j = h_l_out.unsqueeze(1).expand(-1, Nl, -1, -1)
        pair = torch.cat([h_i + h_j, h_i * h_j], dim=-1)
        p_bond = self.bond_mlp(pair)
        p_bond = 0.5 * (p_bond + p_bond.transpose(1, 2))
        return v_xyz, p_atype, p_bond, pharm_logits
