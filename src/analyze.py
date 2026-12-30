import numpy as np, warnings; warnings.filterwarnings("ignore")
from sklearn.ensemble import HistGradientBoostingClassifier as HG, RandomForestClassifier as RF
from sklearn.linear_model import LogisticRegression as LR
from sklearn.pipeline import make_pipeline as mp
from sklearn.preprocessing import StandardScaler as SS
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score as auc
def boot(y,a,b,n=2000):
    r=np.random.default_rng(1); d=[]
    for _ in range(n):
        i=r.integers(0,len(y),len(y)); d.append(auc(y[i],b[i])-auc(y[i],a[i]))
    return np.percentile(d,[2.5,97.5])
cv=StratifiedKFold(5,shuffle=True,random_state=0)
for R,lr in ((1,0.5),(1,1),(2,0.5),(2,1),(2,2),(4,1)):
    d=np.load(f"r_R{R}_lr{lr}.npz"); y=(d["F"]>=.01).astype(int)
    print(f"\nR={R} lr={lr} fail={y.mean():.3f}  max sharpness*lr/2 early={ (d['E'][:,:,-1].max()*lr/2):.2f}  failed runs with min final eig < -1e-6: {np.mean(d['EF'][y==1][:,0]<-1e-6):.2f}, median |grad|={np.median(d['GF'][y==1]):.1e}")
    for T in (100,300,500,1000):
        k=T//10+1; ix=np.unique(np.linspace(0,k-1,11).astype(int))
        l=np.log(d["L"][:,ix]); g=np.log(d["G"][:,ix]+1e-12); e=d["E"][:,ix]
        cur=np.c_[e[:,:,0],e[:,:,1],e[:,:,-1],e.sum(2)]
        F={"loss":l,"loss+grad":np.c_[l,g],"loss+grad+curv":np.c_[l,g,cur]}
        out=[];P={}
        for n,x in F.items():
            a=cross_val_predict(RF(400,min_samples_leaf=3,n_jobs=-1,random_state=0),x,y,cv=cv,method="predict_proba")[:,1]
            b=cross_val_predict(mp(SS(),LR(C=1,max_iter=3000)),x,y,cv=cv,method="predict_proba")[:,1]
            P[n]=a; out.append(f"{n}: RF {auc(y,a):.3f} LR {auc(y,b):.3f}")
        c=boot(y,P["loss+grad"],P["loss+grad+curv"]); c2=boot(y,P["loss"],P["loss+grad+curv"])
        print(f" T={T:4d}",' | '.join(out),f"| dAUC curv over l+g CI [{c[0]:+.3f},{c[1]:+.3f}], over loss [{c2[0]:+.3f},{c2[1]:+.3f}]",flush=True)
# initial-weights baseline (GD is deterministic, so init fixes the outcome)
print("\ninit-weights-only baseline")
for R,lr in ((1,1),(2,1),(4,1)):
    P0=np.random.default_rng(0).uniform(-R,R,(1000,9)); y=(np.load(f"r_R{R}_lr{lr}.npz")["F"]>=.01).astype(int)
    print(R,lr,round(auc(y,cross_val_predict(RF(400,min_samples_leaf=3,n_jobs=-1,random_state=0),P0,y,cv=cv,method="predict_proba")[:,1]),3))
