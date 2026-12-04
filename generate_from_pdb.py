"""Launch the unchanged server run_benchmark implementation."""
import sys
from utils.runtime import execute

if __name__ == '__main__':
    execute('CovaGen-main/CovaGen_uncond_cond/training/optdiffusion/run_benchmark.py', sys.argv[1:], 'optdiffusion.run_benchmark')
