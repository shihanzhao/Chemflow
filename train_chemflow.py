"""Launch the unchanged server pl_train_flow_v2 implementation."""
import sys
from utils.runtime import execute

if __name__ == '__main__':
    execute('CovaGen-main/CovaGen_uncond_cond/training/optdiffusion/pl_train_flow_v2.py', sys.argv[1:], 'optdiffusion.pl_train_flow_v2')
