"""SE(3) equivariance self-test (spec §7.1).

Usage (from .../optdiffusion/):
    python -m modules_v2.equivariance_test

Tests:
  1. PocketEncoder: scalar features INVARIANT under R, t.
  2. VelocityFieldV2:
       v_xyz   EQUIVARIANT  (rotates with R, translation cancels because
                             v_xyz = x_final - x_init both shift by t)
       p_atype INVARIANT
       p_bond  INVARIANT
"""

import sys
import torch
import torch.nn.functional as F

from .pocket_encoder import PocketEncoder
from .velocity_field_v2 import VelocityFieldV2


def random_rotation(device, dtype=torch.float64):
    A = torch.randn(3, 3, device=device, dtype=dtype)
    Q, R = torch.linalg.qr(A)
    Q = Q * torch.sign(torch.diagonal(R)).unsqueeze(0)
    if torch.det(Q) < 0:
        Q[:, 0] = -Q[:, 0]
    return Q


def make_inputs(B=2, Nl=8, Np=20, K_a=10, n_pharm=7, device="cpu", seed=0):
    g = torch.Generator(device=device).manual_seed(seed)
    ligand = {
        "xyz": torch.randn(B, Nl, 3, device=device, generator=g),
        "atom_type": F.one_hot(torch.randint(0, K_a, (B, Nl), device=device, generator=g), K_a).float(),
        "pharm":     F.one_hot(torch.randint(0, n_pharm, (B, Nl), device=device, generator=g), n_pharm).float(),
        "mask":      torch.ones(B, Nl, dtype=torch.bool, device=device),
    }
    pocket = {
        "feat": torch.randn(B, Np, 33, device=device, generator=g),
        "xyz":  torch.randn(B, Np, 3, device=device, generator=g) * 2.0,
        "pharm": F.one_hot(torch.randint(0, n_pharm, (B, Np), device=device, generator=g), n_pharm).float(),
        "mask": torch.ones(B, Np, dtype=torch.bool, device=device),
    }
    t = torch.rand(B, device=device, generator=g)
    return ligand, pocket, t


def rotate_translate(ligand, pocket, R, tau):
    out_l = {**ligand, "xyz": ligand["xyz"] @ R.T + tau}
    out_p = {**pocket, "xyz": pocket["xyz"] @ R.T + tau}
    return out_l, out_p


def test_pocket_encoder(device="cpu", tol=1e-4):
    print("\n=== SE(3) invariance test: PocketEncoder ===")
    enc = PocketEncoder(d=64, n_heads=4, n_layers=2).to(device).eval()
    B, Np = 2, 16
    g = torch.Generator(device=device).manual_seed(42)
    feat = torch.randn(B, Np, 33, device=device, generator=g)
    xyz = torch.randn(B, Np, 3, device=device, generator=g)
    mask = torch.ones(B, Np, dtype=torch.bool, device=device)

    R32 = random_rotation(device).float()
    tau = torch.randn(3, device=device)

    with torch.no_grad():
        h1 = enc(feat, xyz, mask)
        h2 = enc(feat, xyz @ R32.T + tau, mask)
    err = (h1 - h2).abs().max().item()
    ok = err < tol
    print(f"  max |H_p(x) - H_p(Rx+tau)| = {err:.3e}  -> {'PASS' if ok else 'FAIL'}")
    return ok


def test_velocity_field(device="cpu", tol=1e-4):
    print("\n=== SE(3) equivariance test: VelocityFieldV2 ===")
    model = VelocityFieldV2(d=64, n_layers=3, n_heads=4).to(device).eval()
    ligand, pocket, t = make_inputs(device=device)

    R32 = random_rotation(device).float()
    tau = torch.randn(3, device=device)

    with torch.no_grad():
        v1, pa1, pb1 = model(ligand, pocket, t)
        ligand_r, pocket_r = rotate_translate(ligand, pocket, R32, tau)
        v2, pa2, pb2 = model(ligand_r, pocket_r, t)

    err_v  = (v1 @ R32.T - v2).abs().max().item()
    err_pa = (pa1 - pa2).abs().max().item()
    err_pb = (pb1 - pb2).abs().max().item()
    print(f"  max |R*v_xyz - v_xyz_rot|  = {err_v:.3e}   (should be equivariant)")
    print(f"  max |p_atype delta|        = {err_pa:.3e}  (should be invariant)")
    print(f"  max |p_bond  delta|        = {err_pb:.3e}  (should be invariant)")

    ok = (err_v < tol) and (err_pa < tol) and (err_pb < tol)
    print(f"  -> {'PASS' if ok else 'FAIL'}")
    return ok


def count_params(device="cpu"):
    model = VelocityFieldV2(d=256, n_layers=12, n_heads=8).to(device)
    n = sum(p.numel() for p in model.parameters())
    print(f"\n=== VelocityFieldV2(d=256, layers=12) param count: {n:,} ===")
    return n


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    torch.manual_seed(0)
    a = test_pocket_encoder(device)
    b = test_velocity_field(device)
    count_params(device)
    sys.exit(0 if (a and b) else 1)
