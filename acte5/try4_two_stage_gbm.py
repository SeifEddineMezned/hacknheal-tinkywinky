"""try4_two_stage_gbm: Stage A ensemble drug mean + Stage B LightGBM on drug-centred target (PCA-50 expression fitted on cell lines, neighbour residual profiles).
Run from the acte5 folder:  python submitted_tries/try4_two_stage_gbm.py
Writes submitted_tries/try4_two_stage_gbm.csv (columns Id,target). Needs data/{train,test,expression}.csv."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from pipeline import *
tr, te, W = get_world(); pcs = expr_pca(W)      # PCA is unsupervised (expression only)
mean, per_seed = cv(W, pcs, "ensB")               # molecule-grouped 5-fold CV, 3 seeds
print("try4_two_stage_gbm grouped-by-drug CV RMSE", round(mean, 4), [round(x, 4) for x in per_seed])
write_submission(tr, te, W, "ensB", pcs, os.path.join(os.path.dirname(os.path.abspath(__file__)), "try4_two_stage_gbm.csv"))
