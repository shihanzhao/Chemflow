import math
import os
import re
import subprocess
import tempfile
from typing import Optional, Dict

import numpy as np
import torch

try:
    from rdkit import Chem
    from rdkit.Chem import QED, AllChem, Descriptors
    RDKIT_AVAILABLE = True
except ImportError:
    RDKIT_AVAILABLE = False
    Chem = None


_MORGAN_GEN = None
if RDKIT_AVAILABLE:
    try:
        from rdkit import RDLogger
        RDLogger.DisableLog("rdApp.*")
    except Exception:
        pass
    try:
        from rdkit.Chem import rdFingerprintGenerator
        _MORGAN_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    except Exception:
        _MORGAN_GEN = None


def _ensure_ring_info(mol):

    try:
        mol.UpdatePropertyCache(strict=False)
        Chem.FastFindRings(mol)
    except Exception:
        pass


try:
    from optdiffusion.pharm_features import (
        compute_pocket_pharm, init_chem_prior_matrix, N_PHARM,
        PHARM_HBA, PHARM_HBD, PHARM_HPB, PHARM_POS, PHARM_NEG, PHARM_AROM,
    )
except ImportError:

    N_PHARM = 6
    PHARM_HBA, PHARM_HBD, PHARM_HPB, PHARM_POS, PHARM_NEG, PHARM_AROM = range(6)
    init_chem_prior_matrix = None


def qed_score(mol) -> float:

    if mol is None:
        return 0.0
    try:
        _ensure_ring_info(mol)
        return float(QED.qed(mol))
    except Exception:
        return 0.0


def sa_score(mol) -> float:

    if mol is None:
        return 0.0
    try:
        from rdkit.Chem import sascorer
        sa = sascorer.calculateScore(mol)
        return float(max(0.0, min(1.0, (10.0 - sa) / 9.0)))
    except Exception:

        try:
            mw = Descriptors.MolWt(mol)
            return float(max(0.0, min(1.0, (500.0 - mw) / 500.0)))
        except Exception:
            return 0.0


def validity_score(mol) -> float:

    if mol is None:
        return 0.0
    try:
        Chem.SanitizeMol(mol)
        return 1.0
    except Exception:
        return 0.0


def geometry_score(mol,
                   min_dist: float = 0.5,
                   max_diameter: float = 30.0) -> float:

    if mol is None or mol.GetNumConformers() == 0:
        return 0.0
    try:
        conf = mol.GetConformer()
        n = mol.GetNumAtoms()
        if n < 2:
            return 0.0
        coords = np.array([[conf.GetAtomPosition(i).x,
                            conf.GetAtomPosition(i).y,
                            conf.GetAtomPosition(i).z] for i in range(n)])
        d = np.linalg.norm(coords[:, None] - coords[None, :], axis=-1)
        np.fill_diagonal(d, np.inf)
        if float(d.min()) < min_dist:
            return 0.0
        if float(d[np.isfinite(d)].max()) > max_diameter:
            return 0.0
        return 1.0
    except Exception:
        return 0.0


def get_ligand_pharm(mol) -> Optional[torch.Tensor]:

    if mol is None:
        return None
    try:
        n = mol.GetNumAtoms()
        pharm = torch.zeros(n, N_PHARM)
        for i, atom in enumerate(mol.GetAtoms()):
            sym = atom.GetSymbol()
            fc  = atom.GetFormalCharge()
            ar  = atom.GetIsAromatic()
            hs  = atom.GetTotalNumHs()
            if sym == 'O':
                pharm[i, PHARM_HBA] = 1.0
                if hs > 0:
                    pharm[i, PHARM_HBD] = 1.0
                if fc < 0:
                    pharm[i, PHARM_NEG] = 1.0
            elif sym == 'N':
                if fc > 0:
                    pharm[i, PHARM_POS] = 1.0
                if hs > 0:
                    pharm[i, PHARM_HBD] = 1.0
                else:
                    pharm[i, PHARM_HBA] = 1.0
                if ar:
                    pharm[i, PHARM_AROM] = 1.0
            elif sym == 'C':
                pharm[i, PHARM_HPB] = 1.0
                if ar:
                    pharm[i, PHARM_AROM] = 1.0
                    pharm[i, PHARM_HPB] = 0.5
            elif sym == 'S':
                pharm[i, PHARM_HBA] = 0.5
                if hs > 0:
                    pharm[i, PHARM_HBD] = 0.5
            elif sym in ('F', 'Cl', 'Br', 'I'):
                pharm[i, PHARM_HBA] = 0.3
        return pharm
    except Exception:
        return None


def physics_interaction_score(mol,
                              pocket_pos: torch.Tensor,
                              pocket_pharm: torch.Tensor,
                              chem_prior_M: Optional[torch.Tensor] = None,
                              cutoff: float = 5.0,
                              mu: float = 3.5,
                              sigma: float = 1.0,
                              norm_const: float = 15.0) -> float:

    if mol is None or mol.GetNumConformers() == 0:
        return 0.0
    if pocket_pos is None or pocket_pharm is None:
        return 0.0
    try:
        conf = mol.GetConformer()
        n = mol.GetNumAtoms()
        lig_pos = torch.tensor([[conf.GetAtomPosition(i).x,
                                 conf.GetAtomPosition(i).y,
                                 conf.GetAtomPosition(i).z] for i in range(n)],
                               dtype=torch.float32)
        lig_pharm = get_ligand_pharm(mol)
        if lig_pharm is None or lig_pharm.shape[0] == 0:
            return 0.0


        d = (lig_pos.unsqueeze(1) - pocket_pos.unsqueeze(0)).norm(dim=-1)
        gauss = torch.exp(-((d - mu) ** 2) / (2.0 * sigma ** 2))
        gauss = gauss * (d < cutoff).float()

        if chem_prior_M is None:
            assert init_chem_prior_matrix is not None
            chem_prior_M = init_chem_prior_matrix()

        chem = torch.einsum('np,pq,mq->nm', lig_pharm, chem_prior_M, pocket_pharm)
        score = float((chem * gauss).sum().item())
        return float(max(0.0, min(1.0, score / norm_const)))
    except Exception:
        return 0.0


def geom_strain_score(mol,
                      short_bond_A: float = 1.15,
                      clash_A: float = 0.9) -> float:

    if mol is None or mol.GetNumConformers() == 0:
        return 0.0
    try:
        conf = mol.GetConformer()
        n = mol.GetNumAtoms()
        if n < 2:
            return 0.0
        coords = np.array([[conf.GetAtomPosition(i).x,
                            conf.GetAtomPosition(i).y,
                            conf.GetAtomPosition(i).z] for i in range(n)])
        d = np.linalg.norm(coords[:, None] - coords[None, :], axis=-1)
        np.fill_diagonal(d, np.inf)
        nn = d.min(axis=1)
        frac_short = float((nn < short_bond_A).mean())
        frac_clash = float((d < clash_A).any(axis=1).mean())
        penalty = 0.7 * frac_short + 0.3 * frac_clash
        return float(max(0.0, min(1.0, 1.0 - penalty)))
    except Exception:
        return 0.0


def tanimoto_reward(mol, ref_mol, radius: int = 2, n_bits: int = 2048) -> float:

    if mol is None or ref_mol is None:
        return 0.0
    try:
        from rdkit import DataStructs

        def _fp(m):
            _ensure_ring_info(m)
            if _MORGAN_GEN is not None:
                return _MORGAN_GEN.GetFingerprint(m)
            from rdkit.Chem import rdMolDescriptors
            return rdMolDescriptors.GetMorganFingerprintAsBitVect(m, radius, nBits=n_bits)

        return float(DataStructs.TanimotoSimilarity(_fp(mol), _fp(ref_mol)))
    except Exception:
        return 0.0


def vina_reward(mol,
                pocket_pdbqt: str,
                vina_exe: str = 'vina',
                center=(0.0, 0.0, 0.0),
                box_size=(20.0, 20.0, 20.0),
                timeout: int = 60) -> float:

    aff = vina_affinity_raw(mol, pocket_pdbqt, vina_exe, center, box_size, timeout)
    if aff is None:
        return 0.0
    return float(1.0 / (1.0 + math.exp(-(-aff - 6.0) / 2.5)))


def vina_affinity_raw(mol,
                      pocket_pdbqt: str,
                      vina_exe: str = 'vina',
                      center=(0.0, 0.0, 0.0),
                      box_size=(20.0, 20.0, 20.0),
                      timeout: int = 60) -> Optional[float]:

    if mol is None:
        return None
    try:
        from meeko import MoleculePreparation
    except ImportError:
        return None
    try:
        with tempfile.TemporaryDirectory() as tdir:
            prep = MoleculePreparation()
            prep.prepare(mol)
            lig_pdbqt = os.path.join(tdir, 'lig.pdbqt')
            prep.write_pdbqt_file(lig_pdbqt)
            cmd = [vina_exe,
                   '--receptor', pocket_pdbqt,
                   '--ligand',   lig_pdbqt,
                   '--score_only',
                   '--center_x', str(center[0]),
                   '--center_y', str(center[1]),
                   '--center_z', str(center[2]),
                   '--size_x',   str(box_size[0]),
                   '--size_y',   str(box_size[1]),
                   '--size_z',   str(box_size[2]),
                   '--cpu',      '1']
            res = subprocess.run(cmd, capture_output=True, text=True,
                                 timeout=timeout)
            for line in res.stdout.splitlines():
                if 'Affinity' in line:
                    return float(line.split(':')[1].split('(')[0].strip())
        return None
    except Exception:
        return None


def prep_receptor_pdbqt(protein_pdb, out_pdbqt, obabel_exe="obabel"):

    if os.path.isfile(out_pdbqt) and os.path.getsize(out_pdbqt) > 0:
        return out_pdbqt
    try:
        d = os.path.dirname(out_pdbqt)
        if d:
            os.makedirs(d, exist_ok=True)
        subprocess.run([obabel_exe, protein_pdb, "-O", out_pdbqt, "-xr"],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=180)
        return out_pdbqt if (os.path.isfile(out_pdbqt) and os.path.getsize(out_pdbqt) > 0) else None
    except Exception:
        return None


def ligand_centroid(sdf_path):

    try:
        for m in Chem.SDMolSupplier(sdf_path, sanitize=False):
            if m is None or m.GetNumConformers() == 0:
                continue
            c = m.GetConformer()
            p = np.array([list(c.GetAtomPosition(i)) for i in range(m.GetNumAtoms())])
            return p.mean(0).astype("float32")
    except Exception:
        pass
    return None


def mmff_relax_constrained(mol, max_displ=0.4):

    try:
        molH = Chem.AddHs(mol, addCoords=True)
        props = AllChem.MMFFGetMoleculeProperties(molH)
        if props is None:
            return mol
        ff = AllChem.MMFFGetMoleculeForceField(molH, props)
        if ff is None:
            return mol
        for a in molH.GetAtoms():
            if a.GetAtomicNum() > 1:
                ff.MMFFAddPositionConstraint(a.GetIdx(), max_displ, 1.0e3)
        ff.Minimize(maxIts=200)
        return Chem.RemoveHs(molH)
    except Exception:
        return mol


def strain_energy(mol, max_iters: int = 200) -> Optional[float]:

    if not RDKIT_AVAILABLE or mol is None or mol.GetNumConformers() == 0:
        return None
    try:
        molH = Chem.AddHs(mol, addCoords=True)

        ff_pose = AllChem.UFFGetMoleculeForceField(molH)
        if ff_pose is None:
            return None
        e_pose = float(ff_pose.CalcEnergy())

        relaxed = Chem.Mol(molH)
        ff_relax = AllChem.UFFGetMoleculeForceField(relaxed)
        if ff_relax is None:
            return None
        ff_relax.Minimize(maxIts=max_iters)
        e_relaxed = float(ff_relax.CalcEnergy())
        return float(max(0.0, e_pose - e_relaxed))
    except Exception:
        return None


def strain_energy_reward(mol, tau: float = 100.0, max_iters: int = 200) -> float:

    se = strain_energy(mol, max_iters=max_iters)
    if se is None:
        return 0.0
    return float(math.exp(-se / max(tau, 1e-6)))


def vina_fullrec_raw(mol, receptor_pdbqt, centroid, vina_exe,
                     box_size=25.0, timeout=30, mmff_relax=True, obabel_exe="obabel"):

    if mol is None or receptor_pdbqt is None or centroid is None:
        return None
    try:
        m = Chem.Mol(mol)
        if mmff_relax:
            m = mmff_relax_constrained(m)
        if m.GetNumConformers() == 0:
            return None
        from rdkit.Geometry import Point3D
        conf = m.GetConformer()
        cx, cy, cz = float(centroid[0]), float(centroid[1]), float(centroid[2])
        for i in range(m.GetNumAtoms()):
            p = conf.GetAtomPosition(i)
            conf.SetAtomPosition(i, Point3D(float(p.x) + cx, float(p.y) + cy, float(p.z) + cz))
        with tempfile.TemporaryDirectory() as td:
            sdf = os.path.join(td, "lig.sdf")
            pdbqt = os.path.join(td, "lig.pdbqt")
            w = Chem.SDWriter(sdf); w.write(m); w.close()
            subprocess.run([obabel_exe, sdf, "-O", pdbqt],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=30)
            if not (os.path.isfile(pdbqt) and os.path.getsize(pdbqt) > 0):
                return None
            res = subprocess.run(
                [vina_exe, "--receptor", receptor_pdbqt, "--ligand", pdbqt, "--score_only",
                 "--center_x", f"{cx:.3f}", "--center_y", f"{cy:.3f}", "--center_z", f"{cz:.3f}",
                 "--size_x", str(box_size), "--size_y", str(box_size), "--size_z", str(box_size)],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout)
            out = res.stdout.decode(errors="replace") + res.stderr.decode(errors="replace")
            for pat in (r"Estimated Free Energy of Binding\s*:\s*([-+]?\d+\.\d+)",
                        r"Affinity\s*:\s*([-+]?\d+\.\d+)"):
                mm = re.search(pat, out)
                if mm:
                    return float(mm.group(1))
        return None
    except Exception:
        return None


def vina_fullrec_dock(mol, receptor_pdbqt, centroid, vina_exe,
                      box_size=20.0, exhaustiveness=8, num_modes=1,
                      timeout=90, obabel_exe="obabel", box_center=None):

    if mol is None or receptor_pdbqt is None or centroid is None:
        return None
    try:
        from rdkit.Geometry import Point3D
        m = Chem.Mol(mol)
        if m.GetNumConformers() == 0:
            return None
        conf = m.GetConformer()
        cx, cy, cz = float(centroid[0]), float(centroid[1]), float(centroid[2])

        for i in range(m.GetNumAtoms()):
            p = conf.GetAtomPosition(i)
            conf.SetAtomPosition(i, Point3D(float(p.x) + cx, float(p.y) + cy, float(p.z) + cz))


        if box_center is not None:
            bx, by, bz = float(box_center[0]), float(box_center[1]), float(box_center[2])
        else:
            bx, by, bz = cx, cy, cz
        with tempfile.TemporaryDirectory() as td:
            sdf = os.path.join(td, "lig.sdf")
            pdbqt = os.path.join(td, "lig.pdbqt")
            out = os.path.join(td, "out.pdbqt")
            w = Chem.SDWriter(sdf); w.write(m); w.close()

            subprocess.run([obabel_exe, sdf, "-O", pdbqt, "-h"],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=30)
            if not (os.path.isfile(pdbqt) and os.path.getsize(pdbqt) > 0):
                return None
            res = subprocess.run(
                [vina_exe, "--receptor", receptor_pdbqt, "--ligand", pdbqt,
                 "--center_x", f"{bx:.3f}", "--center_y", f"{by:.3f}", "--center_z", f"{bz:.3f}",
                 "--size_x", str(box_size), "--size_y", str(box_size), "--size_z", str(box_size),
                 "--out", out, "--num_modes", str(num_modes),
                 "--exhaustiveness", str(exhaustiveness), "--cpu", "1"],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout)
            txt = res.stdout.decode(errors="replace") + res.stderr.decode(errors="replace")
            for line in txt.splitlines():
                mm = re.match(r"\s+1\s+([-+]?\d+\.\d+)", line)
                if mm:
                    return float(mm.group(1))
        return None
    except Exception:
        return None


class RewardComposer:


    def __init__(self,
                 w_vina:       float = 0.40,
                 w_tanimoto:   float = 0.25,
                 w_strain:     float = 0.15,
                 w_physics:    float = 0.10,
                 w_qed:        float = 0.05,
                 w_sa:         float = 0.05,
                 w_geom:       float = 0.0,
                 use_vina:     bool  = False,
                 vina_exe:     str   = 'vina',
                 vina_box:     float = 20.0,
                 vina_timeout: int   = 60,
                 qed_min:      float = 0.40,
                 strain_min:   float = 0.50,
                 strain_required:   bool = True,
                 validity_required: bool = True,

                 reward_mode:       str   = 'legacy',
                 w_strain_energy:   float = 0.40,
                 strain_tau:        float = 100.0):
        self.w_vina     = w_vina if use_vina else 0.0
        self.w_tanimoto = w_tanimoto
        self.w_strain   = w_strain
        self.w_physics  = w_physics
        self.w_qed      = w_qed
        self.w_sa       = w_sa
        self.w_geom     = w_geom
        self.use_vina   = use_vina
        self.vina_exe   = vina_exe
        self.vina_box   = vina_box
        self.vina_timeout = vina_timeout
        self.qed_min    = qed_min
        self.strain_min = strain_min
        self.strain_req = strain_required
        self.valid_req  = validity_required
        self.reward_mode     = reward_mode
        self.w_strain_energy = w_strain_energy
        self.strain_tau      = strain_tau

        if reward_mode == 'vina_strain':


            sw = self.w_strain_energy
            total = self.w_vina + sw
            assert total > 0, 'vina_strain 模式: w_vina + w_strain_energy 必须 > 0'
            self.w_vina          = self.w_vina / total
            self.w_strain_energy = sw / total
        elif reward_mode == 'vina_qed':


            total = self.w_vina + self.w_qed
            assert total > 0, 'vina_qed 模式: w_vina + w_qed 必须 > 0'
            self.w_vina = self.w_vina / total
            self.w_qed  = self.w_qed / total
        else:
            total = (self.w_vina + self.w_tanimoto + self.w_strain +
                     self.w_physics + self.w_qed + self.w_sa + self.w_geom)
            assert total > 0
            for k in ('w_vina', 'w_tanimoto', 'w_strain', 'w_physics',
                      'w_qed', 'w_sa', 'w_geom'):
                setattr(self, k, getattr(self, k) / total)

    def __call__(self,
                 mol,
                 ref_mol=None,
                 pocket_pos:   Optional[torch.Tensor] = None,
                 pocket_pharm: Optional[torch.Tensor] = None,
                 chem_prior_M: Optional[torch.Tensor] = None,
                 pocket_pdbqt: Optional[str] = None,
                 vina_center=(0.0, 0.0, 0.0),
                 vina_raw=None) -> Dict[str, float]:
        if self.reward_mode == 'vina_strain':
            return self._call_vina_strain(mol, pocket_pdbqt, vina_center, vina_raw)
        if self.reward_mode == 'vina_qed':
            return self._call_vina_qed(mol, pocket_pdbqt, vina_center, vina_raw)
        qed    = qed_score(mol)
        sa     = sa_score(mol)
        valid  = validity_score(mol)
        geom   = geometry_score(mol)
        strain = geom_strain_score(mol)
        tani   = tanimoto_reward(mol, ref_mol) if ref_mol is not None else 0.0
        phys   = physics_interaction_score(mol, pocket_pos, pocket_pharm,
                                           chem_prior_M=chem_prior_M)


        gate_pass = True
        if qed < self.qed_min:
            gate_pass = False
        if self.strain_req and strain < self.strain_min:
            gate_pass = False
        if self.valid_req and valid < 0.5:
            gate_pass = False


        vina_n = 0.0
        if self.use_vina and gate_pass:
            if vina_raw is None and pocket_pdbqt:
                box = (self.vina_box, self.vina_box, self.vina_box)
                vina_raw = vina_affinity_raw(mol, pocket_pdbqt, self.vina_exe,
                                             center=vina_center, box_size=box,
                                             timeout=self.vina_timeout)
            if vina_raw is not None:
                vina_n = float(1.0 / (1.0 + math.exp(-(-vina_raw - 6.0) / 2.5)))

        r = (self.w_vina * vina_n + self.w_tanimoto * tani +
             self.w_strain * strain + self.w_physics * phys +
             self.w_qed * qed + self.w_sa * sa + self.w_geom * geom)
        if not gate_pass:
            r = 0.0

        return {
            'reward':   float(r),
            'vina':     float(vina_n),
            'vina_raw': (float(vina_raw) if vina_raw is not None else float('nan')),
            'tanimoto': float(tani),
            'strain':   float(strain),
            'physics':  float(phys),
            'qed':      float(qed),
            'sa':       float(sa),
            'geom':     float(geom),
            'validity': float(valid),
            'gate':     float(1.0 if gate_pass else 0.0),
        }

    def _call_vina_strain(self, mol, pocket_pdbqt, vina_center, vina_raw) -> Dict[str, float]:

        valid       = validity_score(mol)
        qed         = qed_score(mol)
        strain_geom = geom_strain_score(mol)


        try:
            mw      = float(Descriptors.MolWt(mol)) if mol is not None else float('nan')
            n_heavy = float(mol.GetNumHeavyAtoms()) if mol is not None else float('nan')
        except Exception:
            mw, n_heavy = float('nan'), float('nan')
        se_raw      = strain_energy(mol)
        se_reward   = (float(math.exp(-se_raw / max(self.strain_tau, 1e-6)))
                       if se_raw is not None else 0.0)

        gate_pass = True
        if self.valid_req and valid < 0.5:
            gate_pass = False
        if qed < self.qed_min:
            gate_pass = False
        if self.strain_req and strain_geom < self.strain_min:
            gate_pass = False
        if se_raw is None:
            gate_pass = False

        vina_n = 0.0
        if self.use_vina and gate_pass:
            if vina_raw is None and pocket_pdbqt:
                box = (self.vina_box, self.vina_box, self.vina_box)
                vina_raw = vina_affinity_raw(mol, pocket_pdbqt, self.vina_exe,
                                             center=vina_center, box_size=box,
                                             timeout=self.vina_timeout)
            if vina_raw is not None:
                vina_n = float(1.0 / (1.0 + math.exp(-(-vina_raw - 6.0) / 2.5)))

        r = self.w_vina * vina_n + self.w_strain_energy * se_reward
        if not gate_pass:
            r = 0.0

        return {
            'reward':        float(r),
            'vina':          float(vina_n),
            'vina_raw':      (float(vina_raw) if vina_raw is not None else float('nan')),
            'strain_energy': (float(se_raw) if se_raw is not None else float('nan')),
            'se_reward':     float(se_reward),
            'qed':           float(qed),
            'mw':            float(mw),
            'n_heavy':       float(n_heavy),
            'strain_geom':   float(strain_geom),
            'validity':      float(valid),
            'gate':          float(1.0 if gate_pass else 0.0),
        }

    def _call_vina_qed(self, mol, pocket_pdbqt, vina_center, vina_raw) -> Dict[str, float]:

        valid       = validity_score(mol)
        qed         = qed_score(mol)
        strain_geom = geom_strain_score(mol)
        try:
            mw      = float(Descriptors.MolWt(mol)) if mol is not None else float('nan')
            n_heavy = float(mol.GetNumHeavyAtoms()) if mol is not None else float('nan')
        except Exception:
            mw, n_heavy = float('nan'), float('nan')

        gate_pass = True
        if self.valid_req and valid < 0.5:
            gate_pass = False
        if qed < self.qed_min:
            gate_pass = False
        if self.strain_req and strain_geom < self.strain_min:
            gate_pass = False

        vina_n = 0.0
        if self.use_vina and gate_pass:
            if vina_raw is None and pocket_pdbqt:
                box = (self.vina_box, self.vina_box, self.vina_box)
                vina_raw = vina_affinity_raw(mol, pocket_pdbqt, self.vina_exe,
                                             center=vina_center, box_size=box,
                                             timeout=self.vina_timeout)
            if vina_raw is not None:
                vina_n = float(1.0 / (1.0 + math.exp(-(-vina_raw - 6.0) / 2.5)))

        r = self.w_vina * vina_n + self.w_qed * qed
        if not gate_pass:
            r = 0.0

        return {
            'reward':      float(r),
            'vina':        float(vina_n),
            'vina_raw':    (float(vina_raw) if vina_raw is not None else float('nan')),
            'qed':         float(qed),
            'mw':          float(mw),
            'n_heavy':     float(n_heavy),
            'strain_geom': float(strain_geom),
            'validity':    float(valid),
            'gate':        float(1.0 if gate_pass else 0.0),
        }


if __name__ == '__main__':
    print('=== reward_functions.py 自检 ===')

    if not RDKIT_AVAILABLE:
        print('SKIP: RDKit 未安装')
        exit(0)

    from rdkit.Geometry import Point3D
    import numpy as _np


    smi = 'CC(=O)Oc1ccccc1C(=O)O'
    mol = Chem.MolFromSmiles(smi)
    mol = Chem.AddHs(mol)
    AllChem.EmbedMolecule(mol, randomSeed=42)
    AllChem.MMFFOptimizeMolecule(mol)

    print(f'qed         = {qed_score(mol):.3f}')
    print(f'sa          = {sa_score(mol):.3f}')
    print(f'validity    = {validity_score(mol):.3f}')
    print(f'geometry    = {geometry_score(mol):.3f}')
    print(f'strain_geom = {geom_strain_score(mol):.3f}')


    se = strain_energy(mol)
    print(f'strain_energy (relaxed mol, 应≈0) = {se}')
    print(f'se_reward     (tau=100)           = {strain_energy_reward(mol, tau=100.0):.4f}')


    bad = Chem.Mol(mol)
    conf = bad.GetConformer()
    rng = _np.random.RandomState(0)
    for i in range(bad.GetNumAtoms()):
        p = conf.GetAtomPosition(i)
        conf.SetAtomPosition(i, Point3D(p.x + float(rng.randn()) * 0.3,
                                        p.y + float(rng.randn()) * 0.3,
                                        p.z + float(rng.randn()) * 0.3))
    se_bad = strain_energy(bad)
    print(f'strain_energy (扰动构象, 应 > relaxed) = {se_bad}')
    assert se is not None and se_bad is not None and se_bad > se, 'SE 未能区分应变!'


    comp = RewardComposer(reward_mode='vina_strain', use_vina=False,
                          w_strain_energy=1.0, strain_tau=100.0, qed_min=0.25)
    out = comp(mol)
    print('vina_strain 模式输出:', {k: round(v, 3) for k, v in out.items()})
    assert 0.0 <= out['reward'] <= 1.0
    print('=== 自检通过 ===')
