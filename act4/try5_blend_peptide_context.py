"""Acte IV - try5 : try4 blend, then a small second-stage LightGBM that also sees, for each peptide, the first-stage
scores of the OTHER alleles it is tested against (peptide mean/max/sd, deviation of this allele from the mean, rank).
Uses only peptide and allele columns of the test file (no label of any kind). Second stage is trained on out-of-fold
first-stage scores (results/oof_lgb.npy, results/oof_nn3.npy from src/cv_oof.py) and applied to the test first-stage
scores (results/test_lgb.npy, results/test_nn5.npy from try4). Run from acte4/ after src/cv_oof.py and try4.
Peptide-grouped 5-fold CV AUC: see results/cv_results.csv."""
import sys, os, numpy as np, pandas as pd, lightgbm as lgb
sys.path.insert(0, "src")
from common import load
os.makedirs("submitted_tries", exist_ok=True)
tr, te = load(); y = tr.binder.values
lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
def stage2_table(df, pg, pn, a_index):
    d = pd.DataFrame({"pep": df.peptide.values, "s": (lg(pg) + lg(pn)) / 2})
    g = d.groupby("pep").s
    d["pm"] = g.transform("mean"); d["pmax"] = g.transform("max"); d["psd"] = g.transform("std").fillna(0)
    d["dev"] = d.s - d.pm; d["rk"] = g.rank(pct=True); d["len"] = df.peptide.str.len().values; d["a"] = df.allele.map(a_index).values
    return d[["s", "pm", "pmax", "psd", "dev", "rk", "len", "a"]]
a_index = {a: i for i, a in enumerate(sorted(tr.allele.unique()))}
Ttr = stage2_table(tr, np.load("results/oof_lgb.npy"), np.load("results/oof_nn3.npy"), a_index)
Tte = stage2_table(te, np.load("results/test_lgb.npy"), np.load("results/test_nn5.npy"), a_index)
p = np.mean([lgb.LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=100, subsample=0.8, subsample_freq=1,
              colsample_bytree=0.8, n_jobs=2, verbose=-1, random_state=s).fit(Ttr, y, categorical_feature=["a"]).predict_proba(Tte)[:, 1] for s in range(5)], 0)
pd.DataFrame({"Id": te.Id, "binder": p}).to_csv("submitted_tries/try5_blend_peptide_context.csv", index=False)
