"""General d-m-1 sigmoid net on Boolean tasks. Usage: gen.py rates | gen.py full"""
import numpy as np, itertools, sys, time
s=lambda a:1/(1+np.exp(-np.clip(a,-500,500)))
class Net:
    def __init__(q,d,m):
        q.d,q.m=d,m; X=np.array(list(itertools.product([0,1],repeat=d)),float); q.Y=X.sum(1)%2
        q.Xt=np.c_[X,np.ones(len(X))]; q.n=len(X); q.p=m*(d+1)+m+1; q.XX=np.einsum('ik,il->ikl',q.Xt,q.Xt)
    def fwd(q,P):
        T=P[:,:q.m*(q.d+1)].reshape(-1,q.m,q.d+1); H=s(T@q.Xt.T).transpose(0,2,1)
        V=P[:,-q.m-1:-1]; return H,V,s(np.einsum('sij,sj->si',H,V)+P[:,-1:])
    def loss(q,P): return ((q.fwd(P)[2]-q.Y)**2).mean(1)
    def grad(q,P):
        H,V,o=q.fwd(P); r=2*(o-q.Y)*o*(1-o)/q.n; B=r[:,:,None]*H*(1-H)*V[:,None]
        return np.c_[(B.transpose(0,2,1)@q.Xt).reshape(len(P),-1),np.einsum('si,sij->sj',r,H),r.sum(1)]
    def hess(q,P):
        H,V,o=q.fwd(P); D=q.d+1; H1=H*(1-H); H2=H1*(1-2*H); S=len(P); g=np.empty((S,q.n,q.p))
        for j in range(q.m): g[:,:,D*j:D*j+D]=(V[:,None,j]*H1[:,:,j])[:,:,None]*q.Xt
        g[:,:,-q.m-1:-1]=H; g[:,:,-1]=1; e=o-q.Y; o1=o*(1-o)
        w0=2*o1**2+2*e*o1*(1-2*o); M=(g*w0[:,:,None]).transpose(0,2,1)@g; w=2*e*o1
        for j in range(q.m):
            a=slice(D*j,D*j+D); k=q.m*D+j
            M[:,a,a]+=np.einsum('si,ikl->skl',w*V[:,None,j]*H2[:,:,j],q.XX)
            c=(w*H1[:,:,j])@q.Xt; M[:,a,k]+=c; M[:,k,a]+=c
        return M/q.n
    def check(q):
        P=np.random.default_rng(5).uniform(-2,2,(4,q.p));I=np.eye(q.p)*1e-5
        G=np.stack([(q.loss(P+i)-q.loss(P-i))/2e-5 for i in I],1);HH=np.stack([(q.grad(P+i)-q.grad(P-i))/2e-5 for i in I],1)
        return abs(G-q.grad(P)).max(),abs(HH-q.hess(P)).max()
def run(net,seed,S,lr=1.,R=1.,T=20000,E=1000,record=True):
    P=np.random.default_rng(seed).uniform(-R,R,(S,net.p));L=[];G=[];EV=[];half=None
    for t in range(T+1):
        g=net.grad(P)
        if record and t<=E and t%10==0: L.append(net.loss(P));G.append(np.linalg.norm(g,axis=1));EV.append(np.linalg.eigvalsh(net.hess(P)))
        if t==int(.9*T): half=net.loss(P)
        if t<T: P=P-lr*g
    f=net.loss(P); out=dict(F=f,F90=half,P=P)
    if record: out.update(L=np.array(L).T,G=np.array(G).T,E=np.array(EV).transpose(1,0,2))
    return out
SET={"xor_2-2-1":(2,2),"xor_2-3-1":(2,3),"xor_2-4-1":(2,4),"par3_3-3-1":(3,3),"par3_3-4-1":(3,4)}
if __name__=="__main__":
    if sys.argv[1]=="rates":
        for n,(d,m) in SET.items():
            net=Net(d,m); ck=net.check()
            for lr,R in ((1,1),(1,2),(1,4)):
                t=time.time(); r=run(net,1001,200,lr,R,record=False); f=r["F"]
                print(f"{n:11s} p={net.p} lr={lr} R={R} fail={np.mean(f>=.01):.3f} still falling(>1% in last 10%)={np.mean((f>=.01)&(f<.99*r['F90'])):.3f} loss pct 10/50/90={np.percentile(f,[10,50,90]).round(4)} fd={max(ck):.0e} {time.time()-t:.0f}s",flush=True)
