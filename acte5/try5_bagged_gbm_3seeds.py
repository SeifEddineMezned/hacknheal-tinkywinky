"""try5_bagged_gbm_3seeds  (config: {'bag': 3})
Run from the acte5 folder: python submitted_tries/try5_bagged_gbm_3seeds.py   -> writes try5_bagged_gbm_3seeds.csv (Id,target)."""
import sys, os
here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(here, "..", "src"))
from pipeline2 import *; from tries_cfg import CFG
tr, te, W = get_world2()
cfg = CFG["try5_bagged_gbm_3seeds"]
if "--cv" in sys.argv: print("try5_bagged_gbm_3seeds grouped-by-drug CV RMSE", cv2(W, cfg))
write_sub2(tr, te, W, cfg, os.path.join(here, "try5_bagged_gbm_3seeds.csv"))
