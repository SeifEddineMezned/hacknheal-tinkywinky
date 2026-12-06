"""try1_cell_effect: Global mean + cell-line effect (how much more/less sensitive a cell line is across training drugs).
Run from the acte5 folder:  python submitted_tries/try1_cell_effect.py
Writes submitted_tries/try1_cell_effect.csv (columns Id,target). Needs data/{train,test,expression}.csv."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from pipeline import *
tr, te, W = get_world(); pcs = expr_pca(W)      # PCA is unsupervised (expression only)
mean, per_seed = cv(W, pcs, "cell")               # molecule-grouped 5-fold CV, 3 seeds
print("try1_cell_effect grouped-by-drug CV RMSE", round(mean, 4), [round(x, 4) for x in per_seed])
write_submission(tr, te, W, "cell", pcs, os.path.join(os.path.dirname(os.path.abspath(__file__)), "try1_cell_effect.csv"))
