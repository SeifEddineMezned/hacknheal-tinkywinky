"""Acte II - la cible. Cold-protein drug-target affinity (pKd), metric = RMSE.

Idea: the 68 molecules are the SAME in train and test, only the proteins are new.
So the task is "predict the affinity profile of a new protein over 68 known
molecules". We predict it from the profiles of the most similar training proteins,
using sequence similarity only (no label of any test pair is ever used).

    python src/train.py --data data --esm data/esm2.npz --out results
"""
import argparse, os, re, sys
import numpy as np, pandas as pd, parasail
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize as l2n
from sklearn.model_selection import GroupKFold

# ---- chosen by protein-grouped CV on TRAIN proteins only (never on the leaderboard)
KERNELS = [  # name, bandwidth alpha  (weights = similarity ** alpha)
    ("sw_full", 3.5), ("sw_win_minlen", 5.0), ("sw_win_self", 5.0),
    ("sw_full_gap6", 4.0), ("kmer4", 8.0)]
ESM_ALPHA, ESM_WEIGHT = 12.0, 0.10
SPLIT_SEEDS = (0, 1, 2)


def rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


# ----------------------------------------------------------------- similarities
def kinase_window(s, up=170, dn=130):
    """Catalytic-domain window around the HRD..DFG motifs (kinase-specific prior)."""
    cands = [m.start() for m in re.finditer(r"HRD[LIVMFC]K", s)] or \
            [m.start() for m in re.finditer(r"HRD", s)]
    for h in cands:
        d = s.find("DFG", h)
        if 0 < d - h < 60:
            return s[max(0, h - up): min(len(s), d + dn)]
    if cands:
        h = cands[0]
        return s[max(0, h - up): min(len(s), h + dn + 40)]
    return s


def sw_matrix(seqs, go=11, ge=1, norm="self"):
    """Smith-Waterman (BLOSUM62) all-vs-all, normalised to [0,1]."""
    mat = parasail.blosum62
    n = len(seqs)
    profs = [parasail.profile_create_16(s, mat) for s in seqs]
    ss = np.array([parasail.sw_striped_profile_16(profs[i], seqs[i], go, ge).score
                   for i in range(n)], float)
    S = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            S[i, j] = S[j, i] = parasail.sw_striped_profile_16(profs[i], seqs[j], go, ge).score
    np.fill_diagonal(S, ss)
    if norm == "self":
        N = S / np.sqrt(np.outer(ss, ss))
    else:
        L = np.array([len(s) for s in seqs], float)
        N = S / np.minimum.outer(L, L)
    return N.astype(np.float32)


def build_kernels(allp):
    win = [kinase_window(s) for s in allp]
    K = {"sw_full": sw_matrix(allp),
         "sw_win_self": sw_matrix(win),
         "sw_win_minlen": sw_matrix(win, norm="len"),
         "sw_full_gap6": sw_matrix(allp, go=6, ge=1)}
    v = TfidfVectorizer(analyzer="char", ngram_range=(4, 4), lowercase=False)
    X = l2n(v.fit_transform(allp))          # unsupervised: sequences only, no labels
    K["kmer4"] = np.asarray((X @ X.T).todense()).astype(np.float32)
    return K


def esm_kernel(path, allp, n_train):
    z = np.load(path)
    E = z["E"]
    order = {s: i for i, s in enumerate(sorted(allp))}   # kaggle script sorts the sequences
    E = np.stack([E[order[s]] for s in allp])
    E = E - E[:n_train].mean(0)                          # centre on training proteins only
    E = E / np.linalg.norm(E, axis=1, keepdims=True)
    return np.clip(E @ E.T, 0, None).astype(np.float32)


# ------------------------------------------------------------------- predictor
def nw(Yref, Kmat, tgt, ref, alpha):
    """Similarity-weighted average of the reference proteins' affinity profiles."""
    S = np.clip(Kmat[np.ix_(tgt, ref)].astype(float), 1e-9, None) ** alpha
    return (S / S.sum(1, keepdims=True)) @ Yref


def predict(Y, K, tgt, ref, esm=None):
    P = np.mean([nw(Y[ref], K[n], tgt, ref, a) for n, a in KERNELS], 0)
    if esm is not None:
        P = (1 - ESM_WEIGHT) * P + ESM_WEIGHT * nw(Y[ref], esm, tgt, ref, ESM_ALPHA)
    return P


def folds(n, seed):
    idx = np.arange(n)
    return list(GroupKFold(5, shuffle=True, random_state=seed).split(idx, groups=idx))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--esm", default=None)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    tr = pd.read_csv(os.path.join(a.data, "train.csv"))
    te = pd.read_csv(os.path.join(a.data, "test.csv"))
    prot_tr, prot_te = sorted(tr.protein_sequence.unique()), sorted(te.protein_sequence.unique())
    allp = prot_tr + prot_te
    pidx = {s: i for i, s in enumerate(allp)}
    drugs = sorted(tr.smiles.unique())
    didx = {s: j for j, s in enumerate(drugs)}
    ntr = len(prot_tr)
    Y = np.full((ntr, len(drugs)), np.nan)
    for s, d, t in zip(tr.protein_sequence, tr.smiles, tr.target):
        Y[pidx[s], didx[d]] = t
    assert not np.isnan(Y).any()
    floor = float(Y.min())

    K = build_kernels(allp)
    esm = esm_kernel(a.esm, allp, ntr) if a.esm and os.path.exists(a.esm) else None

    # ---------------- protein-grouped CV (validation proteins never seen) -------
    rows = []
    def cv(fn, name):
        sc = np.array([[rmse(fn(trn, val).ravel(), Y[val].ravel()) for trn, val in folds(ntr, s)]
                       for s in SPLIT_SEEDS])
        rows.append((name, round(sc.mean(), 4), *np.round(sc.mean(1), 4)))
        print(f"{name:34s} {sc.mean():.4f}  per-split {np.round(sc.mean(1), 4)}")
    cv(lambda t, v: np.full((len(v), Y.shape[1]), Y[t].mean()), "constant (train mean)")
    cv(lambda t, v: np.tile(Y[t].mean(0), (len(v), 1)), "per-molecule mean")
    for n, al in KERNELS:
        cv(lambda t, v, n=n, al=al: nw(Y[t], K[n], v, t, al), f"single kernel: {n}")
    cv(lambda t, v: predict(Y, K, v, t), "5-kernel ensemble")
    if esm is not None:
        cv(lambda t, v: predict(Y, K, v, t, esm), "5-kernel + ESM-2 (FINAL)")
    os.makedirs(os.path.join(a.out, "submissions"), exist_ok=True)
    pd.DataFrame(rows, columns=["model", "cv_rmse", "split0", "split1", "split2"]) \
        .to_csv(os.path.join(a.out, "cv_results.csv"), index=False)

    # ---------------- final fit on all 303 training proteins --------------------
    tgt = list(range(ntr, len(allp)))
    P = np.clip(predict(Y, K, tgt, list(range(ntr)), esm), floor, None)
    pm = {s: i for i, s in enumerate(prot_te)}
    pred = [P[pm[s], didx[d]] for s, d in zip(te.protein_sequence, te.smiles)]
    pd.DataFrame({"Id": te.Id, "target": pred}).to_csv(
        os.path.join(a.out, "submissions", "submission_final.csv"), index=False)
    print("wrote submission_final.csv", len(pred))


if __name__ == "__main__":
    main()
