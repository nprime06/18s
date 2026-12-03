"""Spiked-SK sign-descent threshold sweep. H = 2I + lam u u^T + J (J GOE, zero diag, ||J||~2).
r_c = eta_c * S_inf / 2, eta_c = smallest eta (geometric scan) at which l_inf steepest descent diverges."""
import os
os.environ["OMP_NUM_THREADS"]="1"; os.environ["OPENBLAS_NUM_THREADS"]="1"
import numpy as np, json, sys, time
from multiprocessing import Pool
P=0.7633
def spi(H,s,maxit=500):
    for _ in range(maxit):
        t=np.sign(H@s); t[t==0]=s[t==0]
        if np.array_equal(t,s): break
        s=t
    return s
def flip(H,s):
    s=s.copy(); h=H@s; d=np.diag(H)
    while True:
        gain=-4*(s*h-d)            # change in s^T H s from flipping j
        j=int(np.argmax(gain))
        if gain[j]<=1e-10: return s
        h-=2*s[j]*H[:,j]; s[j]*=-1
def sdp_upper(H,iters):
    p=len(H); d=np.zeros(p); best=np.inf
    for t in range(iters):
        e,V=np.linalg.eigh(H-np.diag(d)); v=V[:,-1]
        val=p*e[-1]+d.sum(); best=min(best,val)
        g=1-p*v*v
        d-=(0.5*np.abs(e[-1])+1)/np.sqrt(t+1)*g/ (np.linalg.norm(g)+1e-12)
    return best
def diverges(H,w0,eta,T=2000):
    w=w0.copy(); n0=np.linalg.norm(w0)
    for _ in range(T):
        g=H@w; w=w-eta*np.abs(g).sum()*np.sign(g)
        nw=np.linalg.norm(w)
        if nw>1e6*n0: return True
        if nw<1e-9*n0: return False
    return False
def spike(kind,p,rng):
    if kind=="gauss": u=rng.normal(size=p)
    else:
        k={"flat":p,"half":p//2,"quarter":p//4,"eighth":p//8}[kind]
        u=np.zeros(p); u[rng.choice(p,k,replace=False)]=rng.choice([-1.,1.],k)
    return u/np.linalg.norm(u)
L1={"flat":lambda p:p,"half":lambda p:p/2,"quarter":lambda p:p/4,"eighth":lambda p:p/8,"gauss":lambda p:2*p/np.pi}
def job(a):
    p,kind,x,seed=a
    rng=np.random.default_rng([p,["flat","gauss","half","quarter","eighth"].index(kind),int(x*100),seed])
    lstar=2*P*p/L1[kind](p); lam=x*lstar
    A=rng.normal(size=(p,p))/np.sqrt(p); J=(A+A.T)/np.sqrt(2); np.fill_diagonal(J,0)
    u=spike(kind,p,rng); H=2.0*np.eye(p)+lam*np.outer(u,u)+J
    su=np.sign(u); su[su==0]=rng.choice([-1.,1.],(su==0).sum())
    starts=[su,np.sign(np.linalg.eigh(H)[1][:,-1])]+[rng.choice([-1.,1.],p) for _ in range(100)]
    best=None;S=-np.inf
    for s in starts:
        s=flip(H,spi(H,s)); v=s@H@s
        if v>S: S,best=v,s
    Shi=sdp_upper(H,150) if p<=400 else None
    w0=rng.normal(size=p)
    grid=np.geomspace(0.7,1.6,49)*2/S
    flags=[diverges(H,w0,e) for e in grid]
    idx=[i for i,f in enumerate(flags) if f]
    eta_c=grid[idx[0]] if idx else np.nan
    nonmono=bool(idx) and not all(flags[idx[0]:])
    spike_share=lam*(u@best)**2/S
    return dict(p=p,kind=kind,x=x,seed=seed,lam=lam,lstar=lstar,S_lo=S,S_hi=Shi,
                rc=eta_c*S/2,rc_hi=(eta_c*Shi/2 if Shi else None),nonmono=nonmono,
                spike_share=spike_share,ovl=abs(su@best)/p)
if __name__=="__main__":
    jobs=[(p,k,x,s) for p in (100,200,400,800) for k in ("flat","gauss","half","quarter","eighth")
          for x in (0.0,0.5,0.75,1.0,1.25,1.5,2.0,3.0,5.0) for s in range(4)]
    jobs.sort(key=lambda j:-j[0])   # big first for load balance
    t0=time.time()
    with Pool(4) as pool, open("results.jsonl","w") as f:
        for i,r in enumerate(pool.imap_unordered(job,jobs)):
            f.write(json.dumps(r)+"\n"); f.flush()
            if i%20==0: print(i,len(jobs),f"{time.time()-t0:.0f}s",flush=True)
