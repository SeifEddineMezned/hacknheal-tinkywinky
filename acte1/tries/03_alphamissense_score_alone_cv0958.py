"""Acte I - soumission 03_alphamissense_score_alone_cv0958. Produit results/tries/03_alphamissense_score_alone_cv0958.csv (modele entraine sur tout le train).
Lancer depuis acte1/ :  python tries/03_alphamissense_score_alone_cv0958.py   (donnees: data/train.csv, data/test.csv; cache: cache/)"""
import sys,os,numpy as np,pandas as pd,warnings;warnings.filterwarnings("ignore")
sys.path.insert(0,"src")
import train as T
from features import *
os.makedirs("results/tries",exist_ok=True)
tr=pd.read_csv("data/train.csv");te=pd.read_csv("data/test.csv");y=tr.pathogenic.values
Xtr,Xte=make_features(tr,te,"cache")
FINAL=BASE+NEIGHBOUR+HOTSPOT+GENE_FILE+GNOMAD
def fit(kind,feats):
    return np.mean([T._fit(kind,s,Xtr,y,feats).predict_proba(Xte[feats])[:,1] for s in T.FIT_SEEDS],axis=0)
def save(p):
    r=pd.Series(p).rank().values;r=(r-r.min())/(r.max()-r.min())
    pd.DataFrame({"Id":te.Id,"pathogenic":r}).to_csv("results/tries/03_alphamissense_score_alone_cv0958.csv",index=False)
save(Xte.am.fillna(Xte.am_gene_mean).fillna(0.5).values)
