"""Acte IV - try2: LightGBM on the anchor-aligned peptide positions, allele id and the 34-residue pocket
pseudo-sequence of the allele (all categorical). Run from acte4/ : /try2_lightgbm_pseudoseq.py
Needs data/train.csv, data/test.csv, data/hla_prot.fasta. Writes /try2_lightgbm_pseudoseq.csv.
Peptide-grouped 5-fold CV AUC: 0.931."""
import sys, os, numpy as np, pandas as pd
sys.path.insert(0, "src")
import gbm as G
from common import load, pseudo_sequences
os.makedirs("submitted_tries", exist_ok=True)
tr, te = load(); ps = pseudo_sequences(sorted(tr.allele.unique())); al = {a: i for i, a in enumerate(sorted(ps))}
p = np.mean([G.fit_predict(G.table(tr, ps, al), tr.binder.values, [G.table(te, ps, al)], seed=s, n=1500, lr=0.03, leaves=63)[0] for s in range(3)], 0)
pd.DataFrame({"Id": te.Id, "binder": p}).to_csv("submitted_tries/try2_lightgbm_pseudoseq.csv", index=False)
