"""Acte III - soumission try1_svm_mol2vec. Produit submitted_tries/try1_svm_mol2vec.csv (modele entraine sur tout le train).
Lancer depuis acte3/ :  python submitted_tries/try1_svm_mol2vec.py   (donnees: data/train.csv, data/test.csv)"""
import sys,os,numpy as np,pandas as pd
from scipy.stats import rankdata
from sklearn.ensemble import RandomForestClassifier
from scipy.spatial.distance import cdist
from sklearn.preprocessing import StandardScaler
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
def save(s):pd.DataFrame({"Id":te.Id,"target":rk(s)}).to_csv("submitted_tries/try1_svm_mol2vec.csv",index=False)
# Necessite model_300dim.pkl de Mol2vec (github.com/samoturk/mol2vec, examples/models/), a placer dans data/
from load_m2v import load,sentences
words,X=load("data/model_300dim.pkl");E=np.zeros((len(smi),300),np.float32);unk=words["UNK"]
for i,s in enumerate(smi):
    for w in sentences(s):E[i]+=X[words.get(w,unk)]
Z=StandardScaler().fit_transform(E);Km2=np.exp(-0.5*cdist(Z,Z,"sqeuclidean")/Z.shape[1]).astype(np.float32)
save(svm(Km2,C=4.0))
