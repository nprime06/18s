"""Extension of sweep.py: smaller (p=16,24 with exact S_inf by enumeration; 50) and larger (1600, 3200) p,
a diagonal-shift check (c=3 makes H PSD; c=2 is marginal), and a lock diagnostic at divergence:
cos(w_{t+1}, w_t) (-1 = period-2 ray), s = sign(H w), kappa(s) eta_c/2 and whether s = sign(H s)."""
import os
os.environ["OMP_NUM_THREADS"]="1"; os.environ["OPENBLAS_NUM_THREADS"]="1"
import numpy as np, json, time, sys
from multiprocessing import Pool
from sweep import spi, flip, spike, L1, P
def exact_Sinf(H):
    p=len(H); best=-np.inf; bs=None; m=p-1; CH=1<<min(m,17)
    for start in range(0,1<<m,CH):
        idx=np.arange(start,start+CH,dtype=np.int64)
        B=np.ones((CH,p)); B[:,1:]=1-2*((idx[:,None]>>np.arange(m))&1)
        q=np.einsum("ij,ij->i",B@H,B); j=int(np.argmax(q))
        if q[j]>best: best,bs=q[j],B[j].copy()
    return best,bs
def run(H,w0,eta,T):
    w=w0.copy(); n0=np.linalg.norm(w0)
    for t in range(T):
        g=H@w; wn=w-eta*np.abs(g).sum()*np.sign(g); nw=np.linalg.norm(wn)
        if nw>1e6*n0: return True,float(wn@w/nw/np.linalg.norm(w)),np.sign(H@wn)
        if nw<1e-9*n0: return False,None,None
        w=wn
    return False,None,None
def job(a):
    p,kind,x,seed,c=a
    rng=np.random.default_rng([p,["flat","gauss","half","quarter","eighth"].index(kind),int(x*100),seed,int(c*10)])
    lstar=2*P*p/L1[kind](p); lam=x*lstar
    A=rng.normal(size=(p,p))/np.sqrt(p); J=(A+A.T)/np.sqrt(2); np.fill_diagonal(J,0)
    u=spike(kind,p,rng); H=c*np.eye(p)+lam*np.outer(u,u)+J
    lmin=float(np.linalg.eigvalsh(H)[0]) if p<=1600 else float(np.linalg.eigvalsh(H)[0])
    su=np.sign(u); su[su==0]=rng.choice([-1.,1.],(su==0).sum())
    if p<=24: S,best=exact_Sinf(H); exact=True
    else:
        starts=[su,np.sign(np.linalg.eigh(H)[1][:,-1])]+[rng.choice([-1.,1.],p) for _ in range(100 if p<=800 else 40)]
        best=None;S=-np.inf
        for s in starts:
            s=flip(H,spi(H,s)); v=s@H@s
            if v>S: S,best=v,s
        exact=False
    w0=rng.normal(size=p)
    grid=np.geomspace(0.7,1.6,49)*2/S if p<=800 else np.geomspace(0.8,1.5,33)*2/S
    T=2000 if p<=800 else 1500
    rc=np.nan; diag={}
    for e in grid:
        d,cs,s=run(H,w0,e,T)
        if d:
            rc=e*S/2; diag=dict(cos=cs,klock=float(s@H@s*e/2),kd=float(s@H@s/S),fixed=bool(np.array_equal(np.sign(H@s),s))); break
    return dict(p=p,kind=kind,x=x,seed=seed,c=c,lam=lam,lstar=lstar,lmin=lmin,S=float(S),exact=exact,rc=float(rc),
                spike_share=float(lam*(u@best)**2/S),**diag)
if __name__=="__main__":
    jobs=[(p,k,x,s,c) for p in (16,24,50) for k in ("flat","gauss","half","quarter","eighth")
          for x in (0.0,0.5,0.75,1.0,1.25,1.5,2.0,3.0,5.0) for s in range(4) for c in (2.0,3.0)]
    jobs+=[(p,k,x,s,3.0) for p in (100,200) for k in ("flat","gauss","half","quarter","eighth")
          for x in (0.0,0.5,0.75,1.0,1.25,1.5,2.0,3.0,5.0) for s in range(4)]
    jobs+=[(1600,k,x,s,3.0) for k in ("flat","gauss","quarter") for x in (0.0,1.0,1.25,2.0,5.0) for s in range(2)]
    jobs+=[(3200,"flat",x,s,3.0) for x in (0.0,1.25,5.0) for s in range(2)]
    jobs.sort(key=lambda j:-j[0]); t0=time.time()
    with Pool(4) as pool, open("sign_ext_results.jsonl","w") as f:
        for i,r in enumerate(pool.imap_unordered(job,jobs)):
            f.write(json.dumps(r)+"\n"); f.flush()
            if i%50==0: print(i,len(jobs),f"{time.time()-t0:.0f}s",flush=True)
