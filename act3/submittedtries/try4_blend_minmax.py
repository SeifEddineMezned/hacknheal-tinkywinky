"""Acte III - soumission try4_FINAL_blend_minmax. Produit submitted_tries/try4_FINAL_blend_minmax.csv (modele entraine sur tout le train).
Lancer depuis acte3/ :  python submitted_tries/try4_FINAL_blend_minmax.py   (donnees: data/train.csv, data/test.csv)"""
import sys,os,numpy as np,pandas as pd
from scipy.stats import rankdata
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
sys.path.insert(0,"src")
import train as T
os.makedirs("submitted_tries",exist_ok=True)
tr=pd.read_csv("data/train.csv");te=pd.read_csv("data/test.csv");ntr=len(tr)
y=tr.target.values.astype(int);smi=pd.concat([tr.smiles,te.smiles]).tolist()
f,scaf=T.featurize(smi);K,Aal=T.kernels(f,ntr);D=np.nan_to_num(f["desc"],nan=0.0)
tri,tei=np.arange(ntr),np.arange(ntr,len(smi))
Kmm=sum(K.values())/len(K)
Kt={k:T.tanimoto(f[k]>0) for k in ("morgan2","fmorgan","ap","tt")};Kt.update({k:K[k] for k in ("maccs","desc","alerts")});Ktan=sum(Kt.values())/len(Kt)
def svm(Km,C=2.0):return SVC(C=C,kernel="precomputed").fit(Km[np.ix_(tri,tri)],y).decision_function(Km[np.ix_(tei,tri)])
def krr(Km,lam=0.3):
    ya=2*y-1.0;al=np.linalg.solve(Km[np.ix_(tri,tri)]+lam*np.eye(ntr),ya-ya.mean());return Km[np.ix_(tei,tri)]@al
def rf(X):return RandomForestClassifier(500,n_jobs=-1,random_state=0,max_features=0.1).fit(X[:ntr],y).predict_proba(X[ntr:])[:,1]
def rk(x):return rankdata(x)/len(x)
def save(s):pd.DataFrame({"Id":te.Id,"target":rk(s)}).to_csv("submitted_tries/try4_FINAL_blend_minmax.csv",index=False)
save(rk(svm(Kmm))+rk(krr(Kmm))+rk(rf(np.hstack([f["morgan2"],f["maccs"],D,Aal]))))
