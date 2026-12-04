"""Available server evaluation procedures; not a replacement Glide pipeline."""
from utils.runtime import dispatch

TARGETS = {'vina-single': ('CovaGen-main/tools/20261030_singleblock_vina.py', None), 'vina-double': ('CovaGen-main/tools/20261005_multianchor_full_vina.py', None), 'sa-paired': ('CovaGen-main/tools/20261102_paired_sa_v2.py', None), 'brsa-paired': ('CovaGen-main/tools/20261102_paired_brsa.py', None), 'rascore-paired': ('CovaGen-main/tools/20261102_paired_ra.py', None), 'druglikeness': ('druglikeness_eval/score_druglikeness.py', None), 'se-native': ('CovaGen-main/CovaGen_uncond_cond/training/optdiffusion/strain_energy_eval.py', 'optdiffusion.strain_energy_eval'), 'relax-native': ('CovaGen-main/CovaGen_uncond_cond/training/optdiffusion/ff_relax_sdf.py', 'optdiffusion.ff_relax_sdf'), 'structure-audit': ('CovaGen-main/tools/20261104_filter_audit.py', None), 'region-audit': ('CovaGen-main/tools/20261104_filter_regions66.py', None), 'druglike-audit': ('CovaGen-main/tools/20261104_druglike_gate_audit.py', None)}

if __name__ == '__main__':
    dispatch(TARGETS, __doc__)
