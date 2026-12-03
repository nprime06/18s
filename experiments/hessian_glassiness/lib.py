"""Exact-Hessian glassiness probes for small nets (float64, CPU)."""
import os
os.environ.setdefault("OMP_NUM_THREADS","1")
import numpy as np, torch
from torch.func import functional_call, hessian
torch.set_default_dtype(torch.float64)
torch.set_num_threads(1)

# ---------------- data ----------------
def digits(n=256, d=10, seed=0, classes=10):
    from sklearn.datasets import load_digits
    X,y=load_digits(return_X_y=True)
    rng=np.random.default_rng(seed); idx=rng.permutation(len(X))[:n]
    X=X[idx]; y=y[idx]
    X=X-X.mean(0); U,S,Vt=np.linalg.svd(X,full_matrices=False)
    Z=X@Vt[:d].T; Z/=Z.std(0)
    Y=np.eye(10)[y][:,:classes]
    return torch.tensor(Z),torch.tensor(Y-Y.mean(0)), torch.tensor(y)
def digits_img(n=256, seed=0):
    from sklearn.datasets import load_digits
    X,y=load_digits(return_X_y=True)
    rng=np.random.default_rng(seed); idx=rng.permutation(len(X))[:n]
    X=X[idx]/16.0; X=(X-X.mean())/X.std(); y=y[idx]
    Y=np.eye(10)[y]
    return torch.tensor(X).reshape(-1,1,8,8),torch.tensor(Y-Y.mean(0)),torch.tensor(y)
def teacher(n=256,d=10,k=4,seed=0):
    g=torch.Generator().manual_seed(1000+seed)
    X=torch.randn(n,d,generator=g); W=torch.randn(d,k,generator=g)/np.sqrt(d); a=torch.randn(k,3,generator=g)
    return X,torch.tanh(X@W)@a,None

# ---------------- models ----------------
import torch.nn as nn
ACT={"tanh":nn.Tanh,"relu":nn.ReLU,"gelu":nn.GELU,"linear":nn.Identity}
def mlp(din,widths,dout,act="tanh",bias=True):
    L=[];d=din
    for w in widths: L+=[nn.Linear(d,w,bias=bias),ACT[act]()]; d=w
    L+=[nn.Linear(d,dout,bias=bias)]
    return nn.Sequential(*L)
class CNN(nn.Module):
    def __init__(s,c=4,act="tanh"):
        super().__init__(); s.c=nn.Conv2d(1,c,3,stride=2,padding=1); s.a=ACT[act](); s.f=nn.Linear(c*16,10)
    def forward(s,x): return s.f(s.a(s.c(x)).flatten(1))

class Problem:
    """Flattened-parameter loss with exact Hessian."""
    def __init__(s,model,X,Y,loss="mse",labels=None):
        s.m=model; s.X=X; s.Y=Y; s.loss=loss; s.lab=labels
        s.names=[n for n,_ in model.named_parameters()]; s.shapes=[p.shape for _,p in model.named_parameters()]
        s.sizes=[p.numel() for _,p in model.named_parameters()]
        s.w0=torch.cat([p.detach().flatten() for _,p in model.named_parameters()]).clone()
        s.p=len(s.w0)
    def unflat(s,w):
        out={};i=0
        for n,sh,k in zip(s.names,s.shapes,s.sizes): out[n]=w[i:i+k].view(sh); i+=k
        return out
    def L(s,w):
        f=functional_call(s.m,s.unflat(w),(s.X,))
        if s.loss=="mse": return 0.5*((f-s.Y)**2).sum(1).mean()
        return nn.functional.cross_entropy(f,s.lab)
    def grad(s,w):
        w=w.detach().requires_grad_(True); l=s.L(w); g,=torch.autograd.grad(l,w); return l.item(),g.detach()
    def hess(s,w): return hessian(s.L)(w.detach()).detach().numpy()

# ---------------- Max-Cut machinery (S_inf = max_{s in {+-1}^p} s^T H s) ----------------
def spi(H,s,maxit=300):
    for _ in range(maxit):
        t=np.sign(H@s); t[t==0]=s[t==0]
        if np.array_equal(t,s): break
        s=t
    return s
def flip(H,s):
    s=s.copy(); h=H@s; d=np.diag(H)
    while True:
        gain=-4*(s*h-d); j=int(np.argmax(gain))
        if gain[j]<=1e-10*abs(h).max(): return s
        h-=2*s[j]*H[:,j]; s[j]*=-1
def local_opts(H,R,rng,extra=()):
    p=len(H); starts=list(extra)+[rng.choice([-1.,1.],p) for _ in range(R)]
    S=[];V=[]
    for s in starts:
        s=flip(H,spi(H,s)); S.append(s); V.append(s@H@s)
    return np.array(S),np.array(V)
def sdp_upper(H,iters=200):
    p=len(H); d=np.zeros(p); best=np.inf
    for t in range(iters):
        e,V=np.linalg.eigh(H-np.diag(d)); v=V[:,-1]
        val=p*e[-1]+d.sum(); best=min(best,val)
        g=1-p*v*v
        d-=(0.5*abs(e[-1])+1)/np.sqrt(t+1)*g/(np.linalg.norm(g)+1e-12)
    return best
def outliers(ev, maxk=30):
    """# eigenvalues above the bulk: largest log-gap among the top maxk positive eigs."""
    top=np.sort(ev)[::-1][:maxk]; top=top[top>0]
    if len(top)<2: return 1
    r=np.log(top[:-1]/top[1:]); return int(np.argmax(r))+1

def sign_descent_diverges(H,w0,eta,T=2000):
    w=w0.copy(); n0=np.linalg.norm(w0)
    for _ in range(T):
        g=H@w; w=w-eta*np.abs(g).sum()*np.sign(g)
        nw=np.linalg.norm(w)
        if nw>1e6*n0: return True,np.sign(w)
        if nw<1e-9*n0: return False,None
    return False,None

def analyze(H,rng,R=200,eta_scan=True,sdp=True):
    """All glassiness statistics of a frozen Hessian."""
    p=len(H); ev,EV=np.linalg.eigh(H); ev=ev[::-1]; EV=EV[:,::-1]
    kout=outliers(ev)
    extra=[np.sign(EV[:,i]+1e-15) for i in range(min(5,p))]
    S,V=local_opts(H,R,rng,extra)
    i=int(np.argmax(V)); s=S[i]; Sinf=V[i]
    proj=(EV.T@s)**2*ev                       # S_inf = sum_i lam_i (v_i.s)^2  (exact)
    out=dict(p=p,lam1=ev[0],Sinf=Sinf,kout=kout,Sinf_over_plam1=Sinf/(p*ev[0]),
             trace=np.trace(H), sum_abs_diag_frac=np.abs(np.diag(H)).sum()/Sinf)
    for k in (1,3,10): out[f"G_spec_k{k}"]=1-proj[:k].sum()/Sinf
    out["G_spec_kout"]=1-proj[:kout].sum()/Sinf
    out["G_spec_pos"]=1-proj[ev>0][:kout].sum()/Sinf
    # spike rounding: best sign pattern reachable from the top-k eigenspace alone (no glassy search)
    def round_k(k):
        best=-np.inf
        for _ in range(64 if k>1 else 1):
            c=rng.normal(size=k) if k>1 else np.ones(1)
            t=np.sign(EV[:,:k]@c+1e-15); t=spi(H,t,maxit=1)  # one alignment step only
            best=max(best,t@H@t, (-t)@H@(-t))
        return best
    out["G_round_k1"]=1-round_k(1)/Sinf; out["G_round_kout"]=1-round_k(kout)/Sinf
    # landscape of 1-flip-stable local maxima
    uniq=np.unique(S*S[:,:1],axis=0)       # identify s ~ -s
    out["n_uniq_frac"]=len(uniq)/len(S)
    q=np.abs(S@s)/p
    out["q_mean"]=q.mean(); out["q_top10"]=np.sort(q[np.argsort(V)[-max(2,len(V)//10):]]).mean()
    out["E_med_gap"]=1-np.median(V)/Sinf; out["E_min_gap"]=1-V.min()/Sinf
    out["p_hit_best"]=np.mean(V>=Sinf*(1-1e-9))
    if sdp and p<=1000:
        Shi=sdp_upper(H); out["S_hi"]=Shi; out["sdp_gap"]=Shi/Sinf-1
    if eta_scan:
        w0=rng.normal(size=p); grid=np.geomspace(0.7,1.6,49)*2/Sinf
        out["rc"]=np.nan
        for e in grid:              # first divergence scanning upward (non-monotone cases not checked)
            f,sl=sign_descent_diverges(H,w0,e)
            if f:
                sl[sl==0]=1; out["rc"]=e*Sinf/2; out["kappa_lock"]=sl@H@sl; out["q_lock"]=abs(sl@s)/p; break
    out["s_star"]=s
    return out
