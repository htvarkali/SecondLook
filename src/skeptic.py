import numpy as np, warnings; warnings.filterwarnings("ignore")
from pilot import *
from sklearn.ensemble import RandomForestClassifier as RF
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score as auc
def sc(x,y): return cross_val_predict(RF(300,min_samples_leaf=3,n_jobs=-1,random_state=0),x,y,cv=StratifiedKFold(5,shuffle=True,random_state=0),method="predict_proba")[:,1]
def ci(y,a,b,n=1000):
    r=np.random.default_rng(1);d=[]
    for _ in range(n):
        i=r.integers(0,len(y),len(y));d.append(auc(y[i],b[i])-auc(y[i],a[i]))
    return np.percentile(d,[2.5,97.5]).round(3)
for R,lr in((2,1),(4,1)):
    d=np.load(f"r_R{R}_lr{lr}.npz"); y=(d["F"]>=.01).astype(int)
    P=np.random.default_rng(0).uniform(-R,R,(1000,9)); snap={}
    O=[];
    for t in range(1001):
        if t%10==0: O.append(np.sort(np.c_[fwd(P)[1][:,1:3]],1)); O[-1]=np.c_[O[-1],np.sort(fwd(P)[1][:,[0,3]],1)]
        if t in(100,300,500,1000): snap[t]=P.copy()
        P=P-lr*grad(P)
    O=np.array(O).transpose(1,0,2)
    for T in(100,300,500):
        k=T//10+1; ix=np.unique(np.linspace(0,k-1,11).astype(int))
        l=np.log(d["L"][:,ix]); g=np.log(d["G"][:,ix]+1e-12); e=d["E"][:,ix]
        cur=np.c_[e[:,:,0],e[:,:,1],e[:,:,-1],e.sum(2)]; o=O[:,ix].reshape(1000,-1)
        lg=np.c_[l,g]; S={"l+g":lg,"l+g+curv":np.c_[lg,cur],"l+g+per-example outputs":np.c_[lg,o],"l+g+outputs+curv":np.c_[lg,o,cur],"weights@T":snap[T]}
        A={n:sc(x,y) for n,x in S.items()}
        print(f"R={R} lr={lr} T={T}", {n:round(auc(y,a),3) for n,a in A.items()}, "curv over l+g+outputs CI",ci(y,A["l+g+per-example outputs"],A["l+g+outputs+curv"]),flush=True)
        if T==500 or T==300:
            # loss-only observed longer: how many steps does loss+grad need to match curvature?
            for T2 in(400,500,600,700,800):
                if T2>T:
                    ii=np.unique(np.linspace(0,T2//10,11).astype(int)); print("   loss+grad only, watched to",T2,round(auc(y,sc(np.c_[np.log(d['L'][:,ii]),np.log(d['G'][:,ii]+1e-12)],y)),3),flush=True)
