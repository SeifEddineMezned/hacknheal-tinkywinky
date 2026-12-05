"""Run on a Kaggle GPU notebook (T4) with the competition data attached.
Mean-pooled ESM-2 (650M, layer 33) embedding for each of the 379 proteins, using
1022-residue windows (stride 511) for long proteins. Sequences only - no labels.
Output: esm2.npz  (E: 379x1280, rows follow sorted(all sequences))."""
import os, glob, subprocess, sys, hashlib, numpy as np, pandas as pd, torch
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "fair-esm"], check=True)
import esm
D = os.path.dirname(glob.glob("/kaggle/input/**/train.csv", recursive=True)[0]) + "/"
tr, te = pd.read_csv(D + "train.csv"), pd.read_csv(D + "test.csv")
seqs = sorted(set(tr.protein_sequence) | set(te.protein_sequence))
h = hashlib.md5("".join(seqs).encode()).hexdigest()
model, alphabet = esm.pretrained.esm2_t33_650M_UR50D()
model = model.eval().cuda().half()
bc = alphabet.get_batch_converter()
W, ST = 1022, 511
E = []
for s in seqs:
    vs = []
    for j in range(0, max(1, len(s) - W + ST), ST):
        c = s[j:j + W]
        if not c:
            continue
        _, _, toks = bc([("p", c)])
        with torch.no_grad():
            r = model(toks.cuda(), repr_layers=[33])["representations"][33][0, 1:len(c) + 1]
        vs.append(r.float().mean(0).cpu().numpy())
    E.append(np.mean(vs, 0))
np.savez_compressed("/kaggle/working/esm2.npz", E=np.stack(E).astype(np.float32),
                    md5=np.array([h]), n=np.array([len(seqs)]))
