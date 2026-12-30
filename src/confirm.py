"""Frozen test: fit on Claude's R=1, lr=1 runs, score once on Codex's independent runs."""
import csv,sys,numpy as np
from sklearn.ensemble import RandomForestClassifier as RF
from sklearn.metrics import roc_auc_score as auc
rows=list(csv.DictReader(open(sys.argv[1]))); print("\ncols",list(rows[0]),len(rows))
f=lambda k:np.array([float(r[k]) for r in rows]).reshape(200,101)
sd,st=f("seed"),f("step"); assert (sd==sd[:,:1]).all() and (st==np.arange(0,1001,10)).all() and len(set(sd[:,0]))==200
Lc,Gc=f("loss"),f("grad_norm"); Ec=np.stack([f(f"eig_{i}") for i in range(1,10)],2)
Fc=f("final_loss")[:,0]; suc=f("success")[:,0]
print("finite",np.isfinite(Ec).all(),"sorted",(np.diff(Ec,axis=2)>=0).all(),"label ok",((Fc<.01)==(suc==1)).all(),"fail",int((Fc>=.01).sum()))
print("final loss range near cutoff: max success",Fc[Fc<.01].max(),"min fail",Fc[Fc>=.01].min())
z=np.load("r_R1_lr1.npz"); L,G,E,F=(z[k] for k in "LGEF")
# overlap: match starting loss+grad
m=[(i,int(j)) for i in range(200) for j in np.where((abs(L[:,0]-Lc[i,0])<1e-9)&(abs(G[:,0]-Gc[i,0])<1e-9))[0]]
print("shared starting points (codex,claude):",m)
for i,j in m: print("  agreement on shared run: loss",abs(L[j]-Lc[i]).max(),"eig",abs(E[j]-Ec[i]).max(),"final",abs(F[j]-Fc[i]))
keep=np.ones(1000,bool); keep[[j for _,j in m]]=False      # drop shared runs from training
ytr=(F>=.01).astype(int)[keep]; yte=(Fc>=.01).astype(int)
def feats(l,g,e,T):
    ix=np.unique(np.linspace(0,T//10,11).astype(int)); l=np.log(l[:,ix]); g=np.log(g[:,ix]+1e-12); e=e[:,ix]
    c=np.c_[e[:,:,0],e[:,:,1],e[:,:,-1],e.sum(2)]
    return {"loss":l,"loss+grad":np.c_[l,g],"loss+grad+curv":np.c_[l,g,c],"curv only":c}
rng=np.random.default_rng(1)
pos,neg=np.where(yte==1)[0],np.where(yte==0)[0]
B=[np.r_[rng.choice(pos,len(pos)),rng.choice(neg,len(neg))] for _ in range(5000)]
q=lambda v:np.percentile(v,[2.5,97.5]).round(3)
for T in (100,300,500,1000):
    tr,te=feats(L[keep],G[keep],E[keep],T),feats(Lc,Gc,Ec,T); P={}
    for n in tr: P[n]=RF(400,min_samples_leaf=3,n_jobs=-1,random_state=0).fit(tr[n],ytr).predict_proba(te[n])[:,1]
    b={n:np.array([auc(yte[i],p[i]) for i in B]) for n,p in P.items()}
    print(f"T={T}",{n:(round(auc(yte,p),3),q(b[n]).tolist()) for n,p in P.items()})
    print("   gain over loss+grad",round(auc(yte,P["loss+grad+curv"])-auc(yte,P["loss+grad"]),3),q(b["loss+grad+curv"]-b["loss+grad"]).tolist())
    # practical: restart the 20% most suspicious runs
    for n in("loss+grad","loss+grad+curv"):
        k=np.argsort(-P[n])[:40]; print(f"   flag top 40 of 200 by {n}: catches {yte[k].sum()}/33 failures, {40-yte[k].sum()} false alarms")
    if T==300: pd_curv=P["loss+grad+curv"]
# single interpretable features at T=300 on Codex data, direction fixed from Claude data
print("single features at step T (direction fixed on training data)")
for T in(100,300,500):
    k=T//10
    for n,a,b_ in(("eig_min",E[keep][:,k,0],Ec[:,k,0]),("eig_2",E[keep][:,k,1],Ec[:,k,1]),("eig_max",E[keep][:,k,-1],Ec[:,k,-1]),("trace",E[keep][:,k].sum(1),Ec[:,k].sum(1)),("loss",L[keep][:,k],Lc[:,k]),("grad",G[keep][:,k],Gc[:,k])):
        s=1 if auc(ytr,a)>.5 else -1; print(f"  T={T} {n}: train {auc(ytr,s*a):.3f} test {auc(yte,s*b_):.3f} ({'higher' if s>0 else 'lower'} = fail)")
