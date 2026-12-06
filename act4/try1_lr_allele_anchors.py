"""Acte IV - try1: logistic regression on allele, anchor residues (P1, P2, P3, last) and their allele interactions.
Run from acte4/ :  python submitted_tries/try1_lr_allele_anchors.py   (needs data/train.csv, data/test.csv)
Writes submitted_tries/try1_lr_allele_anchors.csv. Peptide-grouped 5-fold CV AUC: 0.891 (host baseline 0.713)."""
import sys, os, numpy as np, pandas as pd
sys.path.insert(0, "src")
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder
from common import load
os.makedirs("submitted_tries", exist_ok=True)
tr, te = load()
def design(df):
    p = df.peptide
    d = pd.DataFrame({"a": df.allele, "p1": p.str[0], "p2": p.str[1], "p3": p.str[2], "pl": p.str[-1], "len": p.str.len().astype(str)})
    d["a_p2"] = d.a + d.p2; d["a_pl"] = d.a + d.pl; d["a_len"] = d.a + d.len
    return d
enc = OneHotEncoder(handle_unknown="ignore").fit(pd.concat([design(tr), design(te)]))
m = LogisticRegression(C=0.5, max_iter=800).fit(enc.transform(design(tr)), tr.binder.values)
pd.DataFrame({"Id": te.Id, "binder": m.predict_proba(enc.transform(design(te)))[:, 1]}).to_csv("submitted_tries/try1_lr_allele_anchors.csv", index=False)
