"""Acte I - soumission 10_FINAL_lightgbm_xgboost_rank_average_cv0976. Produit results/tries/10_FINAL_lightgbm_xgboost_rank_average_cv0976.csv (modele entraine sur tout le train).
Lancer depuis acte1/ :  python tries/10_FINAL_lightgbm_xgboost_rank_average_cv0976.py   (donnees: data/train.csv, data/test.csv; cache: cache/)"""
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
    pd.DataFrame({"Id":te.Id,"pathogenic":r}).to_csv("results/tries/10_FINAL_lightgbm_xgboost_rank_average_cv0976.csv",index=False)
pl=fit("lgb",FINAL);px=fit("xgb",FINAL)
save(((pd.Series(pl).rank()+pd.Series(px).rank())/2).values)
