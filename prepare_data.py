"""Data preparation using the downloaded server implementation."""
from utils.runtime import dispatch

TARGETS = {'clean-split': ('CovaGen-main/CovaGen_uncond_cond/training/optdiffusion/prep_clean_split_v2.py', 'optdiffusion.prep_clean_split_v2'), 'spindr-lmdb': ('CovaGen-main/CovaGen_uncond_cond/training/optdiffusion/build_spindr_lmdb.py', 'optdiffusion.build_spindr_lmdb'), 'spindr-split': ('CovaGen-main/CovaGen_uncond_cond/training/optdiffusion/spindr_leak_filter.py', 'optdiffusion.spindr_leak_filter'), 'leak-check': ('CovaGen-main/CovaGen_uncond_cond/training/optdiffusion/leak_recheck.py', 'optdiffusion.leak_recheck')}

if __name__ == '__main__':
    dispatch(TARGETS, __doc__)
