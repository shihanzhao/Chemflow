"""Atom-space Flow Matching for v2 architecture.

Implements architecture_spec_v1.0 §4:
  §4.1.1  xyz       — OT-CFM (continuous, linear interpolation)
  §4.1.2  atom_type — Absorbing-state Discrete FM (default; Campbell 2024-style)
                      with optional hard / soft (deprecated, leaks GT) modes
  §4.1.3  bond_type — Discrete FM (categorical, pairwise, class-weighted CE)
  §4.2    L_total = λ_xyz * L_xyz + λ_atype * L_atype + λ_bond * L_bond

Absorbing-state DFM (atype_mode='absorbing'):
  - Input vocabulary is K_a + 1: the extra class at idx K_a is MASK.
  - At time t, each atom is independently MASK with probability (1 - t).
  - Output head predicts only the K_a real classes (cannot output MASK).
  - L_atype is computed ONLY on positions that were MASKed in the input,
    which is the principled formulation from Campbell 2024 eq. (12).
  - Sampling: start with all-MASK, confidence-pick (1/n_steps × N) atoms to
    unmask at each ODE step.
"""

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F

try:
    from scipy.optimize import linear_sum_assignment
    _SCIPY_OK = True
except ImportError:
    _SCIPY_OK = False


# atom_type order: C, N, O, F, P, S, Cl, Br, I, Other
DEFAULT_ATYPE_WEIGHTS = torch.tensor(
    [0.5, 1.0, 1.0, 3.0, 5.0, 3.0, 4.0, 8.0, 8.0, 2.0], dtype=torch.float32
)
# bond_type order: none, single, double, triple, aromatic
DEFAULT_BOND_WEIGHTS = torch.tensor(
    [0.1, 1.0, 1.5, 5.0, 1.0], dtype=torch.float32
)

_VALID_ATYPE_MODES = ("absorbing", "hard", "soft")


class AtomSpaceFlowMatching:
    """Joint Flow Matching over (xyz, atom_type, bond_type)."""

    def __init__(
        self,
        sigma_min: float = 1e-4,
        use_per_sample_ot: bool = False,
        lambda_xyz: float = 1.0,
        lambda_atype: float = 0.5,
        lambda_bond: float = 2.0,
        lambda_pharm: float = 0.3,
        atype_class_weights: Optional[torch.Tensor] = None,
        bond_class_weights: Optional[torch.Tensor] = None,
        atype_mode: str = "absorbing",
        use_soft_atype: Optional[bool] = None,
    ):
        self.sigma_min = sigma_min
        self.use_per_sample_ot = use_per_sample_ot and _SCIPY_OK
        self.lambda_xyz = lambda_xyz
        self.lambda_atype = lambda_atype
        self.lambda_bond = lambda_bond
        self.lambda_pharm = lambda_pharm
        self.atype_class_weights = atype_class_weights
        self.bond_class_weights = bond_class_weights
        # back-compat: use_soft_atype overrides atype_mode if explicitly set
        if use_soft_atype is not None:
            atype_mode = "soft" if use_soft_atype else "hard"
        assert atype_mode in _VALID_ATYPE_MODES, \
            f"atype_mode must be one of {_VALID_ATYPE_MODES}, got {atype_mode}"
        self.atype_mode = atype_mode
        if use_per_sample_ot and not _SCIPY_OK:
            print("[FM-v2] warning: scipy not available; per-sample OT disabled.")

    # ─────────────────────────── helpers ────────────────────────────────

    def interpolate_xyz(self, x_0: torch.Tensor, x_1: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        t_ = t.view(-1, 1, 1)
        alpha = 1.0 - (1.0 - self.sigma_min) * t_
        beta  = (1.0 - self.sigma_min) * t_
        return alpha * x_0 + beta * x_1

    def velocity_xyz(self, x_0: torch.Tensor, x_1: torch.Tensor) -> torch.Tensor:
        return (1.0 - self.sigma_min) * (x_1 - x_0)

    def _per_sample_ot_match(self, x_0: torch.Tensor, x_1: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        B, Nl, _ = x_0.shape
        out = x_0.clone()
        x_0_cpu = x_0.detach().cpu().numpy()
        x_1_cpu = x_1.detach().cpu().numpy()
        for b in range(B):
            L = int(mask[b].sum().item())
            if L <= 1:
                continue
            diff = x_1_cpu[b, :L, None, :] - x_0_cpu[b, None, :L, :]
            cost = (diff ** 2).sum(-1)
            _, col_ind = linear_sum_assignment(cost)
            out[b, :L] = x_0[b][col_ind]
        return out

    @staticmethod
    def _broadcast_t(t: torch.Tensor, target_shape: Tuple[int, ...]) -> torch.Tensor:
        ndim = len(target_shape)
        view = (t.shape[0],) + (1,) * (ndim - 1)
        return t.view(*view)

    def interpolate_categorical(self, p_1: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """Used by the legacy 'hard' / 'soft' atype paths. Not used by absorbing."""
        K = p_1.shape[-1]
        p_0 = torch.full_like(p_1, 1.0 / K)
        t_ = self._broadcast_t(t, p_1.shape)
        beta = (1.0 - self.sigma_min) * t_
        alpha = 1.0 - beta
        return alpha * p_0 + beta * p_1

    @staticmethod
    def sample_categorical(p_t: torch.Tensor) -> torch.Tensor:
        shape = p_t.shape
        K = shape[-1]
        flat = p_t.reshape(-1, K).clamp(min=1e-12)
        idx = torch.multinomial(flat, num_samples=1).squeeze(-1)
        return idx.view(*shape[:-1])

    # ───────────────────────── training loss ─────────────────────────────

    def compute_loss(
        self,
        model,
        ligand: Dict[str, torch.Tensor],
        pocket: Dict[str, torch.Tensor],
        t: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        x_1     = ligand["xyz"]
        a_1_oh  = ligand["atom_type"]   # (B, N, K_a) — GT one-hot (10 classes)
        b_1_oh  = ligand["bond_type"]
        mask    = ligand["mask"]
        B, Nl, _ = x_1.shape
        K_a = a_1_oh.shape[-1]          # 10
        K_b = b_1_oh.shape[-1]          # 5
        device = x_1.device

        if t is None:
            t = torch.rand(B, device=device)

        # ── xyz ─────────────────────────────────────────────────────────
        x_0 = torch.randn_like(x_1) * getattr(self, 'source_sigma', 1.0)
        if self.use_per_sample_ot:
            x_0 = self._per_sample_ot_match(x_0, x_1, mask)
        x_t = self.interpolate_xyz(x_0, x_1, t)
        v_true_xyz = self.velocity_xyz(x_0, x_1)

        # ── atom_type — branch on mode ──────────────────────────────────
        gt_atype = a_1_oh.argmax(-1)        # (B, N) idx in [0, K_a)
        is_masked = None                    # only set by absorbing mode

        if self.atype_mode == "absorbing":
            # input vocab is K_a + 1, with MASK at idx K_a
            K_a_in = K_a + 1
            MASK_IDX = K_a
            mask_prob = (1.0 - t).view(-1, 1).clamp(min=0.0, max=1.0)
            is_masked_raw = torch.rand(B, Nl, device=device) < mask_prob
            is_masked = is_masked_raw & mask
            input_idx = torch.where(
                is_masked_raw,
                torch.full_like(gt_atype, MASK_IDX),
                gt_atype,
            )
            atype_t_oh = F.one_hot(input_idx, K_a_in).float()
        elif self.atype_mode == "hard":
            p_t_atype = self.interpolate_categorical(a_1_oh, t)
            atype_t_idx = self.sample_categorical(p_t_atype)
            atype_t_oh = F.one_hot(atype_t_idx, K_a).float()
        else:  # 'soft' (deprecated — leaks GT; kept only for ablations)
            atype_t_oh = self.interpolate_categorical(a_1_oh, t)

        ligand_t = {
            **ligand,
            "xyz": x_t,
            "atom_type": atype_t_oh,
        }
        v_pred_xyz, p_pred_atype, p_pred_bond, pharm_logits = model(ligand_t, pocket, t)

        # ── losses ──────────────────────────────────────────────────────
        mask_f = mask.float()
        diff_xyz = ((v_pred_xyz - v_true_xyz) ** 2).sum(-1)
        L_xyz = (diff_xyz * mask_f).sum() / mask_f.sum().clamp(min=1.0)

        # categorical CE — forced fp32 (spec §7.3) to avoid fp16 underflow
        with torch.amp.autocast(device_type="cuda", enabled=False):
            atype_w = self.atype_class_weights.to(device) if self.atype_class_weights is not None else None
            p_pred_atype_f32 = p_pred_atype.float()
            L_atype_raw = F.cross_entropy(
                p_pred_atype_f32.permute(0, 2, 1), gt_atype,
                weight=atype_w, reduction="none",
            )
            if self.atype_mode == "absorbing":
                gate = (is_masked).float()      # already AND'd with mask above
                denom = gate.sum().clamp(min=1.0)
                L_atype = (L_atype_raw * gate).sum() / denom
            else:
                L_atype = (L_atype_raw * mask_f).sum() / mask_f.sum().clamp(min=1.0)

            gt_bond = b_1_oh.argmax(-1)
            bond_w = self.bond_class_weights.to(device) if self.bond_class_weights is not None else None
            p_pred_bond_f32 = p_pred_bond.float()
            L_bond_raw = F.cross_entropy(
                p_pred_bond_f32.permute(0, 3, 1, 2), gt_bond,
                weight=bond_w, reduction="none",
            )
            mask_pair = (mask.unsqueeze(1) & mask.unsqueeze(2)).float()
            L_bond = (L_bond_raw * mask_pair).sum() / mask_pair.sum().clamp(min=1.0)

            # ── L_pharm: 多标签 BCE 监督 PharmPredictor ──
            # ligand["pharm"] 是 multi-hot (HBA + NEG 可同时出现)，所以用 BCE
            gt_pharm = ligand["pharm"].float()                # (B, N, 7)
            pharm_logits_f32 = pharm_logits.float()
            L_pharm_raw = F.binary_cross_entropy_with_logits(
                pharm_logits_f32, gt_pharm, reduction="none",
            ).sum(-1)                                          # (B, N)
            L_pharm = (L_pharm_raw * mask_f).sum() / mask_f.sum().clamp(min=1.0)

        L_total = (
            self.lambda_xyz   * L_xyz
            + self.lambda_atype * L_atype
            + self.lambda_bond  * L_bond
            + self.lambda_pharm * L_pharm
        )
        out = {
            "loss":     L_total,
            "L_xyz":    L_xyz.detach(),
            "L_atype":  L_atype.detach(),
            "L_bond":   L_bond.detach(),
            "L_pharm":  L_pharm.detach(),
        }
        if is_masked is not None:
            out["frac_masked"] = (is_masked.float().sum() / mask_f.sum().clamp(min=1.0)).detach()
        return out

    # ───────────────────────── sampling ──────────────────────────────────

    @torch.no_grad()
    def sample(
        self,
        model,
        pocket: Dict[str, torch.Tensor],
        Nl: int,
        n_steps: int = 50,
        solver: str = "heun",
        K_a: int = 10,
        K_b: int = 5,
        n_pharm: int = 7,
        sigma_init: float = 1.0,
        device: Optional[str] = None,
        atype_mode: Optional[str] = None,
    ) -> Dict[str, torch.Tensor]:
        """Dispatch to the appropriate sampler based on atype_mode."""
        mode = atype_mode or self.atype_mode
        if mode == "absorbing":
            return self._sample_absorbing(
                model, pocket, Nl, n_steps, solver, K_a, K_b, n_pharm, sigma_init, device,
            )
        return self._sample_legacy(
            model, pocket, Nl, n_steps, solver, K_a, K_b, n_pharm, sigma_init, device,
        )

    # ── absorbing-state sampler (preferred) ──────────────────────────────

    @torch.no_grad()
    def _sample_absorbing(
        self, model, pocket, Nl, n_steps, solver, K_a, K_b, n_pharm, sigma_init, device,
    ) -> Dict[str, torch.Tensor]:
        if device is None:
            device = pocket["xyz"].device
        B = pocket["xyz"].shape[0]
        K_a_in = K_a + 1
        MASK_IDX = K_a

        # initial state: all atoms MASKED, xyz ~ N(0, sigma_init^2)
        state_idx = torch.full((B, Nl), MASK_IDX, dtype=torch.long, device=device)
        x_xyz = torch.randn(B, Nl, 3, device=device) * sigma_init
        mask_l = torch.ones(B, Nl, dtype=torch.bool, device=device)
        lig_pharm = torch.zeros(B, Nl, n_pharm, device=device)
        lig_pharm[..., -1] = 1.0  # None class — inference-time has no ligand pharm

        dt = 1.0 / n_steps
        last_p_pred_bond = None
        for i in range(n_steps):
            t = i / n_steps
            t_next = min(t + dt, 1.0)
            t_vec = torch.full((B,), t, device=device)

            atype_t_oh = F.one_hot(state_idx, K_a_in).float()
            ligand_t = {
                "xyz":       x_xyz,
                "atom_type": atype_t_oh,
                "pharm":     lig_pharm,
                "mask":      mask_l,
            }
            v_pred, p_pred_atype, p_pred_bond, _ = model(ligand_t, pocket, t_vec)
            last_p_pred_bond = p_pred_bond

            # ── xyz integration (continuous FM) ─────────────────────────
            if solver == "heun":
                x_mid = x_xyz + dt * v_pred
                v_mid, _, _, _ = model(
                    {**ligand_t, "xyz": x_mid},
                    pocket,
                    torch.full((B,), t_next, device=device),
                )
                x_xyz = x_xyz + dt * 0.5 * (v_pred + v_mid)
            else:
                x_xyz = x_xyz + dt * v_pred

            # ── atype unmasking schedule ────────────────────────────────
            # Target: at end of step i, fraction t_next of atoms unmasked.
            target_unmasked = int(round(t_next * Nl))
            currently_unmasked = (state_idx != MASK_IDX).sum(-1)  # (B,) — per molecule
            n_to_unmask = target_unmasked - currently_unmasked    # (B,)

            if (n_to_unmask > 0).any():
                # confidence-based pick: per-position max softmax probability
                prob = F.softmax(p_pred_atype.float(), dim=-1)    # (B, N, K_a)
                max_conf, predicted_idx = prob.max(-1)            # (B, N), (B, N)
                # invalidate non-masked positions so they're never picked
                is_currently_masked = (state_idx == MASK_IDX)     # (B, N)
                score = max_conf.masked_fill(~is_currently_masked, float("-inf"))

                # batch-wise topk: pick max(n_to_unmask) positions, then gate
                k_max = int(n_to_unmask.max().item())
                top_conf, top_pos = score.topk(k_max, dim=-1)      # (B, k_max)
                picked_pred = predicted_idx.gather(-1, top_pos)    # (B, k_max)

                # per-row mask: only keep first n_to_unmask[b] picks if their score is finite
                row_thresh = n_to_unmask.unsqueeze(-1)
                col_idx = torch.arange(k_max, device=device).unsqueeze(0).expand(B, -1)
                keep = (col_idx < row_thresh) & torch.isfinite(top_conf)

                if keep.any():
                    batch_idx = torch.arange(B, device=device).unsqueeze(-1).expand(-1, k_max)
                    new_state = state_idx.clone()
                    new_state[batch_idx[keep], top_pos[keep]] = picked_pred[keep]
                    state_idx = new_state

        # ── final cleanup: any atom still MASK → argmax of last prediction ──
        still_masked = (state_idx == MASK_IDX)
        if still_masked.any():
            atype_t_oh = F.one_hot(state_idx, K_a_in).float()
            ligand_t = {
                "xyz":       x_xyz,
                "atom_type": atype_t_oh,
                "pharm":     lig_pharm,
                "mask":      mask_l,
            }
            _, p_pred_atype, p_pred_bond, _ = model(
                ligand_t, pocket, torch.ones(B, device=device)
            )
            last_p_pred_bond = p_pred_bond
            predicted_idx = F.softmax(p_pred_atype.float(), dim=-1).argmax(-1)
            state_idx = torch.where(still_masked, predicted_idx, state_idx)

        bond_idx = F.softmax(last_p_pred_bond.float(), dim=-1).argmax(-1)
        return {
            "xyz":       x_xyz,
            "atom_type": state_idx,   # (B, Nl) idx in [0, K_a)
            "bond_type": bond_idx,    # (B, Nl, Nl) idx in [0, K_b)
        }

    # ── legacy sampler (hard/soft) — kept for ablations ──────────────────

    @torch.no_grad()
    def _sample_legacy(
        self, model, pocket, Nl, n_steps, solver, K_a, K_b, n_pharm, sigma_init, device,
    ) -> Dict[str, torch.Tensor]:
        if device is None:
            device = pocket["xyz"].device
        B = pocket["xyz"].shape[0]

        x_xyz = torch.randn(B, Nl, 3, device=device) * sigma_init
        p_atype = torch.full((B, Nl, K_a), 1.0 / K_a, device=device)
        p_bond  = torch.full((B, Nl, Nl, K_b), 1.0 / K_b, device=device)
        mask_l = torch.ones(B, Nl, dtype=torch.bool, device=device)
        lig_pharm = torch.zeros(B, Nl, n_pharm, device=device)
        lig_pharm[..., -1] = 1.0

        dt = 1.0 / n_steps
        for i in range(n_steps):
            t = i / n_steps
            t_vec = torch.full((B,), t, device=device)

            atype_t_idx = self.sample_categorical(p_atype) if i > 0 \
                          else torch.randint(0, K_a, (B, Nl), device=device)
            atype_t_oh = F.one_hot(atype_t_idx, K_a).float()

            ligand_t = {
                "xyz":       x_xyz,
                "atom_type": atype_t_oh,
                "pharm":     lig_pharm,
                "mask":      mask_l,
                "bond_type": torch.zeros(B, Nl, Nl, K_b, device=device),
            }
            v_pred, p_pred_atype, p_pred_bond, _ = model(ligand_t, pocket, t_vec)

            if solver == "heun":
                x_mid = x_xyz + dt * v_pred
                t_next = min(t + dt, 1.0)
                t_vec_next = torch.full((B,), t_next, device=device)
                ligand_mid = {**ligand_t, "xyz": x_mid}
                v_mid, _, _, _ = model(ligand_mid, pocket, t_vec_next)
                x_xyz = x_xyz + dt * 0.5 * (v_pred + v_mid)
            else:
                x_xyz = x_xyz + dt * v_pred

            t_new = min(t + dt, 1.0)
            p_atype_1 = F.softmax(p_pred_atype, dim=-1)
            p_bond_1  = F.softmax(p_pred_bond,  dim=-1)
            p_atype = (1.0 - t_new) * (1.0 / K_a) + t_new * p_atype_1
            p_bond  = (1.0 - t_new) * (1.0 / K_b) + t_new * p_bond_1

        return {
            "xyz":        x_xyz,
            "atom_type":  p_atype.argmax(-1),
            "bond_type":  p_bond.argmax(-1),
        }
