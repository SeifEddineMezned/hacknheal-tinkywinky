"""Acte IV - try3: pan-specific neural network (peptide one-hot+BLOSUM62, allele pocket pseudo-sequence + allele
embedding, allele-specific read-out), 5 seeds averaged. Run from acte4/ :  /try3_nn_pan_specific.py
Needs data/train.csv, data/test.csv, data/hla_prot.fasta. Writes /try3_nn_pan_specific.csv.
Peptide-grouped 5-fold CV AUC: 0.934 (3 seeds)."""
import sys, os, numpy as np, pandas as pd
sys.path.insert(0, "src")
import nn as N
from common import load, pseudo_sequences, blosum62
os.makedirs("submitted_tries", exist_ok=True)
tr, te = load(); ps = pseudo_sequences(sorted(tr.allele.unique())); B = blosum62(); al = {a: i for i, a in enumerate(sorted(ps))}
X, A = N.encode(tr, ps, B); Xt, At = N.encode(te, ps, B); I = tr.allele.map(al).values; It = te.allele.map(al).values
p = np.mean([N.fit_predict(X, A, I, tr.binder.values, [(Xt, At, It)], len(al), head=True, epochs=8, seed=s)[0] for s in range(5)], 0)
pd.DataFrame({"Id": te.Id, "binder": p}).to_csv("submitted_tries/try3_nn_pan_specific.csv", index=False)
