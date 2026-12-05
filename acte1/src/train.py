"""Gene-grouped cross-validation, ablations and final predictions.

Usage:  python src/train.py --data data --cache cache --out results
Outputs results/cv_results.csv, results/oof_predictions.csv, results/feature_importance.csv and
results/submissions/submission_{final,no_hotspot}.csv

Anti-overfitting rules followed:
  * folds split by gene (validation genes never seen in training, as in the test set);
  * every result repeated over 3 different gene splits; a change is kept only when its gain
    exceeds the spread between splits (about 0.001-0.002 AUC);
  * nothing is tuned on the public leaderboard.
"""
import argparse
import os
import sys
import warnings

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

from features import BASE, GENE_FILE, GNOMAD, HOTSPOT, NEIGHBOUR, SUBSTITUTION_ONLY, make_features

warnings.filterwarnings("ignore")
LGB_PARAMS = dict(n_estimators=600, learning_rate=0.03, num_leaves=31, min_child_samples=40, subsample=0.8,
                  subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0)
XGB_PARAMS = dict(n_estimators=800, learning_rate=0.03, max_depth=5, subsample=0.8, colsample_bytree=0.7,
                  min_child_weight=5, reg_lambda=2, tree_method="hist", n_jobs=2)
SPLIT_SEEDS = (0, 1, 2)
FIT_SEEDS = (0, 1, 2, 3, 4)


def lgb_model(seed):
    return lgb.LGBMClassifier(**LGB_PARAMS, random_state=seed, verbose=-1)


def xgb_model(seed):
    return xgb.XGBClassifier(**XGB_PARAMS, random_state=seed)


def _fit(kind, seed, X, y, feats):
    if kind == "lgb":
        m = lgb_model(seed)
        m.fit(X[feats], y, categorical_feature=["ref", "alt"])
    else:
        m = xgb_model(seed)
        m.fit(X[feats], y)
    return m


def cv_oof(X, y, groups, feats, kind="lgb", seed=0):
    oof = np.zeros(len(X))
    for trn, val in GroupKFold(5, shuffle=True, random_state=seed).split(X, y, groups):
        m = _fit(kind, seed, X.iloc[trn], y[trn], feats)
        oof[val] = m.predict_proba(X.iloc[val][feats])[:, 1]
    return oof


def ensemble(p_lgb, p_xgb):
    """Rank average of the two models, rescaled to [0, 1] (AUC depends only on the ranking)."""
    r = (rankdata(p_lgb) + rankdata(p_xgb)) / 2
    return (r - r.min()) / (r.max() - r.min())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--cache", default="cache")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    os.makedirs(f"{a.out}/submissions", exist_ok=True)

    train, test = pd.read_csv(f"{a.data}/train.csv"), pd.read_csv(f"{a.data}/test.csv")
    y, groups = train.pathogenic.values, train.gene.values
    Xtr, Xte = make_features(train, test, a.cache)

    FINAL = BASE + NEIGHBOUR + HOTSPOT + GENE_FILE + GNOMAD
    sets = {
        "substitution + position only": (SUBSTITUTION_ONLY, "lgb"),
        "base (AlphaMissense + pLDDT + physico-chemistry)": (BASE, "lgb"),
        "base + neighbour context": (BASE + NEIGHBOUR, "lgb"),
        "base + neighbour + hotspot": (BASE + NEIGHBOUR + HOTSPOT, "lgb"),
        "+ gene-level AlphaMissense summary": (BASE + NEIGHBOUR + HOTSPOT + GENE_FILE, "lgb"),
        "final features, without AlphaMissense": ([f for f in FINAL if not f.startswith(("am", "gf_am"))], "lgb"),
        "final features, LightGBM": (FINAL, "lgb"),
        "final features, XGBoost": (FINAL, "xgb"),
    }
    rows, oofs = [], {}
    for name, (feats, kind) in sets.items():
        aucs = []
        for s in SPLIT_SEEDS:
            o = cv_oof(Xtr, y, groups, feats, kind, s)
            oofs[(name, s)] = o
            aucs.append(roc_auc_score(y, o))
        rows.append({"model": name, "n_features": len(feats), "cv_auc_mean": np.mean(aucs),
                     "cv_auc_sd": np.std(aucs), "cv_auc_per_split": " ".join(f"{x:.4f}" for x in aucs)})
        print(f"{name:52s} AUC {np.mean(aucs):.4f} +- {np.std(aucs):.4f}")
    ens = [roc_auc_score(y, ensemble(oofs[("final features, LightGBM", s)], oofs[("final features, XGBoost", s)]))
           for s in SPLIT_SEEDS]
    rows.append({"model": "FINAL: LightGBM + XGBoost rank average", "n_features": len(FINAL),
                 "cv_auc_mean": np.mean(ens), "cv_auc_sd": np.std(ens),
                 "cv_auc_per_split": " ".join(f"{x:.4f}" for x in ens)})
    print(f"{'FINAL: LightGBM + XGBoost rank average':52s} AUC {np.mean(ens):.4f} +- {np.std(ens):.4f}")
    am_only = Xtr.am.fillna(Xtr.am_gene_mean).fillna(0.5)
    rows.append({"model": "AlphaMissense score alone (no training)", "n_features": 1,
                 "cv_auc_mean": roc_auc_score(y, am_only), "cv_auc_sd": 0.0, "cv_auc_per_split": ""})
    pd.DataFrame(rows).to_csv(f"{a.out}/cv_results.csv", index=False)
    pd.DataFrame({"Id": train.Id, "gene": train.gene, "pathogenic": y,
                  "oof_final": ensemble(oofs[("final features, LightGBM", 0)], oofs[("final features, XGBoost", 0)])}
                 ).to_csv(f"{a.out}/oof_predictions.csv", index=False)

    def fit_all(feats):
        pl = np.mean([_fit("lgb", s, Xtr, y, feats).predict_proba(Xte[feats])[:, 1] for s in FIT_SEEDS], axis=0)
        px = np.mean([_fit("xgb", s, Xtr, y, feats).predict_proba(Xte[feats])[:, 1] for s in FIT_SEEDS], axis=0)
        return ensemble(pl, px)

    pd.DataFrame({"Id": test.Id, "pathogenic": fit_all(FINAL)}).to_csv(
        f"{a.out}/submissions/submission_final.csv", index=False)
    no_hot = BASE + NEIGHBOUR + GENE_FILE + GNOMAD
    pd.DataFrame({"Id": test.Id, "pathogenic": fit_all(no_hot)}).to_csv(
        f"{a.out}/submissions/submission_no_hotspot.csv", index=False)
    m = _fit("lgb", 0, Xtr, y, FINAL)
    imp = pd.Series(m.booster_.feature_importance("gain"), index=FINAL)
    (imp / imp.sum()).sort_values(ascending=False).to_csv(f"{a.out}/feature_importance.csv", header=["gain_share"])
    print("wrote submissions to", f"{a.out}/submissions")


if __name__ == "__main__":
    main()
