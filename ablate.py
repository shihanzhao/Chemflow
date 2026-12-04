"""Inference ablations and the original chemical-prior aggregation."""
from utils.runtime import dispatch

TARGETS = {'components': ('CovaGen-main/CovaGen_uncond_cond/training/optdiffusion/run_benchmark_ablate.py', 'optdiffusion.run_benchmark_ablate'), 'chemical': ('CovaGen-main/CovaGen_uncond_cond/training/optdiffusion/ablate_chemprior.py', 'optdiffusion.ablate_chemprior'), 'aggregate': ('CovaGen-main/CovaGen_uncond_cond/training/optdiffusion/agg_chemprior_ablation.py', 'optdiffusion.agg_chemprior_ablation')}

if __name__ == '__main__':
    dispatch(TARGETS, __doc__)
