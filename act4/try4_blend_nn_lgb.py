"""Acte IV - try4: rank average of try3 (NN, 5 seeds) and try2 (LightGBM, 3 seeds).
Run from acte4/ :  python /try4_blend_nn_lgb.py. Peptide-grouped 5-fold CV AUC: 0.935 (out-of-fold, results/oof_*.npy)."""
import sys, os, numpy as np, pandas as pd
sys.path.insert(0, "src")
import gbm as G, nn as N
from scipy.stats import rankdata
from common import load, pseudo_sequences, blosum62
os.makedirs("submitted_tries", exist_ok=True)
tr, te = load(); y = tr.binder.values; ps = pseudo_sequences(sorted(tr.allele.unique())); B = blosum62(); al = {a: i for i, a in enumerate(sorted(ps))}
pg = np.mean([G.fit_predict(G.table(tr, ps, al), y, [G.table(te, ps, al)], seed=s, n=1500, lr=0.03, leaves=63)[0] for s in range(3)], 0)
X, A = N.encode(tr, ps, B); Xt, At = N.encode(te, ps, B); I = tr.allele.map(al).values; It = te.allele.map(al).values
pn = np.mean([N.fit_predict(X, A, I, y, [(Xt, At, It)], len(al), head=True, epochs=8, seed=s)[0] for s in range(5)], 0)
np.save("results/test_lgb.npy", pg); np.save("results/test_nn5.npy", pn)
r = lambda v: rankdata(v) / len(v)
pd.DataFrame({"Id": te.Id, "binder": (r(pg) + r(pn)) / 2}).to_csv("submitted_tries/try4_blend_nn_lgb.csv", index=False)
