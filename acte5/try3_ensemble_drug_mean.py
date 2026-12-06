"""try3_ensemble_drug_mean: Drug mean = average of 16 weak structure models (kNN/KRR/SVR on 5 fingerprints, RF on MACCS) + cell effect.
Run from the acte5 folder:  python submitted_tries/try3_ensemble_drug_mean.py
Writes submitted_tries/try3_ensemble_drug_mean.csv (columns Id,target). Needs data/{train,test,expression}.csv."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from pipeline import *
tr, te, W = get_world(); pcs = expr_pca(W)      # PCA is unsupervised (expression only)
mean, per_seed = cv(W, pcs, "ens")               # molecule-grouped 5-fold CV, 3 seeds
print("try3_ensemble_drug_mean grouped-by-drug CV RMSE", round(mean, 4), [round(x, 4) for x in per_seed])
write_submission(tr, te, W, "ens", pcs, os.path.join(os.path.dirname(os.path.abspath(__file__)), "try3_ensemble_drug_mean.csv"))
