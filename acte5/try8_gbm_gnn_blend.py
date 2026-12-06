"""try8_gbm_gnn_blend (submission 8; was developed as try15): 0.8 * (try5 two-stage bagged LightGBM) + 0.2 * (molecular-graph GNN fused with PCA-50 expression, mean of 3 seeds, 8 epochs).
Act II recycle: GNN + dual-modality (drug graph + expression) fusion.  Weight 0.2 / epoch 8 / 3 seeds chosen on grouped-by-molecule CV only.
Run from the acte5 folder: python submitted_tries/try8_gbm_gnn_blend.py  [--cv]   -> writes try8_gbm_gnn_blend.csv (Id,target)."""
import sys, os
here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(here, "..", "src"))
from pipeline2 import *; from tries_cfg import CFG; from gnn import *
W_GNN, EPOCH, NSEED = 0.2, 8, 3
tr, te, W = get_world2(); pcs = pcs_of(W, 50); G = featurise(W.drugs); cfg = CFG["try5_bagged_gbm_3seeds"]
def blend(P, Q, seed=0):
    gbm = predict_cfg(W, P, Q, cfg, seed)
    gnn = np.mean([gnn_predict(W, P, Q, pcs, G, "full", (EPOCH,), 100 * seed + k)[EPOCH] for k in range(NSEED)], 0)
    return (1 - W_GNN) * gbm + W_GNN * gnn
if "--cv" in sys.argv:
    for s in (0, 1):
        sq = n = 0
        for f in drug_folds(W.tr_d, 5, s):
            P = np.setdiff1d(W.tr_d, f); M = blend(P, f, s); y = W.Y[f]; m = ~np.isnan(y); sq += ((M[m] - y[m]) ** 2).sum(); n += m.sum()
        print("try15 grouped-by-drug CV RMSE, fold seed", s, np.sqrt(sq / n))
Q = W.te_d; M = blend(W.tr_d, Q, 0); pos = {d: i for i, d in enumerate(Q)}
qi = te.smiles.map(W.dix).map(pos).values.astype(int); ci = te.cell_line_id.map(W.cix).values.astype(int)
pd.DataFrame({"Id": te.Id, "target": M[qi, ci]}).to_csv(os.path.join(here, "try8_gbm_gnn_blend.csv"), index=False)
print("written", len(te), "rows")
