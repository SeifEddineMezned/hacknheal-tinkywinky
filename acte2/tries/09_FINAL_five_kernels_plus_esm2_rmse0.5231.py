"""Acte II - soumission 09_FINAL_five_kernels_plus_esm2_rmse0.5231. Produit results/tries/09_FINAL_five_kernels_plus_esm2_rmse0.5231.csv (modele entraine sur tout le train).
Lancer depuis acte2/ :  python tries/09_FINAL_five_kernels_plus_esm2_rmse0.5231.py   (donnees: data/train.csv, data/test.csv, data/esm2.npz)"""
import sys,os,numpy as np,pandas as pd
sys.path.insert(0,"src")
import train as T
os.makedirs("results/tries",exist_ok=True)
tr=pd.read_csv("data/train.csv");te=pd.read_csv("data/test.csv")
prot_tr,prot_te=sorted(tr.protein_sequence.unique()),sorted(te.protein_sequence.unique());allp=prot_tr+prot_te
pidx={s:i for i,s in enumerate(allp)};drugs=sorted(tr.smiles.unique());didx={s:j for j,s in enumerate(drugs)};ntr=len(prot_tr)
Y=np.full((ntr,len(drugs)),np.nan)
for s,d,t in zip(tr.protein_sequence,tr.smiles,tr.target):Y[pidx[s],didx[d]]=t
assert not np.isnan(Y).any();floor=float(Y.min())
K=T.build_kernels(allp);al=dict(T.KERNELS)
esm=T.esm_kernel("data/esm2.npz",allp,ntr)
tgt=list(range(ntr,len(allp)));ref=list(range(ntr));pm={s:i for i,s in enumerate(prot_te)};nt=len(tgt)
def save(P):
    P=np.clip(P,floor,None);pred=[P[pm[s],didx[d]] for s,d in zip(te.protein_sequence,te.smiles)]
    pd.DataFrame({"Id":te.Id,"target":pred}).to_csv("results/tries/09_FINAL_five_kernels_plus_esm2_rmse0.5231.csv",index=False)
save(T.predict(Y,K,tgt,ref,esm))
