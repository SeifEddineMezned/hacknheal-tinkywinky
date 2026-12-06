"""try6_scale_1p2: try5 (bagged two-stage GBM) with the drug-mean deviation from the global mean multiplied by 1.2.
Run from the acte5 folder: python submitted_tries/try6_scale_1p2.py"""
import sys, os
here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(here, "..", "src"))
from pipeline2 import *; from tries_cfg import CFG
tr, te, W = get_world2(); cfg = CFG["try6_scale_1p2"]
if "--cv" in sys.argv: print("try6_scale_1p2 grouped-by-drug CV RMSE", cv2(W, cfg))
write_sub2(tr, te, W, cfg, os.path.join(here, "try6_scale_1p2.csv"))
