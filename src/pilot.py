"""XOR pilot: 2-2-1 sigmoid net, full-batch GD, MSE. Does early curvature add to loss?"""
import numpy as np, csv, time
X=np.array([[0,0],[0,1],[1,0],[1,1]],float); Y=np.array([0,1,1,0],float)
Xt=np.c_[X,np.ones(4)]                      # bias column
s=lambda a:1/(1+np.exp(-np.clip(a,-500,500)))
# params P: (S,9) = th1(3), th2(3), v1, v2, c
def fwd(P):
    T=P[:,:6].reshape(-1,2,3); A=np.einsum('sjk,ik->sij',T,Xt); H=s(A)
    z=np.einsum('sij,sj->si',H,P[:,6:8])+P[:,8:9]; return H,s(z)
def loss(P): return ((fwd(P)[1]-Y)**2).mean(1)
def dz(P,H):
    V=P[:,6:8]; H1=H*(1-H); S=len(P); g=np.empty((S,4,9))
    for j in (0,1): g[:,:,3*j:3*j+3]=(V[:,None,j]*H1[:,:,j])[:,:,None]*Xt
    g[:,:,6:8]=H; g[:,:,8]=1; return g,H1
def grad(P):
    H,o=fwd(P); g,_=dz(P,H); return np.einsum('si,sik->sk',2*(o-Y)*o*(1-o),g)/4
def hess(P):
    H,o=fwd(P); g,H1=dz(P,H); V=P[:,6:8]; e=o-Y; o1=o*(1-o); o2=o1*(1-2*o)
    M=np.einsum('si,sik,sil->skl',2*o1**2+2*e*o2,g,g)
    w=2*e*o1; XX=np.einsum('ik,il->ikl',Xt,Xt); H2=H1*(1-2*H)
    for j in (0,1):
        a=slice(3*j,3*j+3)
        M[:,a,a]+=np.einsum('si,ikl->skl',w*V[:,None,j]*H2[:,:,j],XX)
        c=np.einsum('si,ik->sk',w*H1[:,:,j],Xt); M[:,a,6+j]+=c; M[:,6+j,a]+=c
    return M/4
def check():
    P=np.random.default_rng(9).uniform(-2,2,(5,9)); h=1e-5; I=np.eye(9)*h
    G=np.stack([(loss(P+I[k])-loss(P-I[k]))/(2*h) for k in range(9)],1)
    HH=np.stack([(grad(P+I[k])-grad(P-I[k]))/(2*h) for k in range(9)],1)
    return abs(G-grad(P)).max(),abs(HH-hess(P)).max()
def run(lr,R,S=1000,T=20000,E=1000,every=10,seed=0):
    P=np.random.default_rng(seed).uniform(-R,R,(S,9)); L=[];G=[];EV=[]
    for t in range(T+1):
        g=grad(P)
        if t<=E and t%every==0:
            L.append(loss(P));G.append(np.linalg.norm(g,axis=1));EV.append(np.linalg.eigvalsh(hess(P)))
        if t<T: P=P-lr*g
    return np.array(L).T,np.array(G).T,np.array(EV).transpose(1,0,2),loss(P),np.linalg.norm(grad(P),axis=1),np.linalg.eigvalsh(hess(P))
if __name__=="__main__":
    print("finite-diff max err grad,hess:",check())
    for R in (1,2,4):
        for lr in (0.5,1,2,5):
            t=time.time(); r=run(lr,R); np.savez_compressed(f"r_R{R}_lr{lr}.npz",L=r[0],G=r[1],E=r[2],F=r[3],GF=r[4],EF=r[5])
            f=r[3]; print(f"R={R} lr={lr} fail={np.mean(f>=.01):.3f}  final-loss pct10/50/90/max={np.percentile(f,[10,50,90,100]).round(4)}  fail&loss>.05={np.mean(f>.05):.3f} {time.time()-t:.0f}s",flush=True)
