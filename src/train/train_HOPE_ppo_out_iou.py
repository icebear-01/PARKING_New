import os
import runpy
import sys

_SRC_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _SRC_ROOT not in sys.path:
    sys.path.insert(0, _SRC_ROOT)

if __name__ == "__main__":
    runpy.run_module("train.unsupervised.train_HOPE_ppo_out_iou", run_name="__main__")
