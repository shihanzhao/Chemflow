"""Building-block-based regeneration: single or double block."""
from utils.runtime import dispatch

TARGETS = {'single': ('CovaGen-main/tools/20261030_singleblock.py', None), 'double': ('CovaGen-main/tools/20261002_multianchor_full.py', None)}

if __name__ == '__main__':
    dispatch(TARGETS, __doc__)
