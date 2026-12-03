"""Matrix (spectral / scaled-Muon) spiked spin-glass threshold sweep.
H = c I + lam u u^T + J on vec(W), W n x n, J GOE (d=n^2, zero diag, ||J||~2), u = vec(U0)/sqrt(k),
U0 a rank-k partial isometry. lam* = 1.62 n/k (spike energy lam*k = glassy energy ~1.62 n at lam=0, measured).
r_c = eta_c S_op/2 with exact polar; NS (5-step quintic) as comparison."""
import os
os.environ["OMP_NUM_THREADS"]="1"; os.environ["OPENBLAS_NUM_THREADS"]="1"
import numpy as np, json, time, sys
from multiprocessing import Pool
from muon_lib import *
E_GLASS=1.62
def scan(H,W0,grid,ns):
    n=W0.shape[0]
    for i,eta in enumerate(grid):
        W=W0.copy(); n0=np.linalg.norm(W0); f=ns_polar if ns else polar
        for t in range(2000):
            P,nuc=f(unvec(H@vec(W),n)); Wn=W-eta*nuc*P; nw=np.linalg.norm(Wn)
            if nw>1e6*n0:
                cs=float(np.sum(Wn*W)/nw/np.linalg.norm(W)); Pd=polar(unvec(H@vec(Wn),n))[0]
                return i,eta,cs,Pd,t
            if nw<1e-9*n0: break
            W=Wn
    return None,np.nan,None,None,None
def job(a):
    n,rk,x,seed,c=a; k=n if rk=="full" else max(1,n//4)
    rng=np.random.default_rng([n,k,int(x*100),seed,int(c*10)])
    lam=x*E_GLASS*n/k; H,U0=make_H(n,lam,k,rng,c=c)
    lmin=float(np.linalg.eigvalsh(H)[0])
    starts=[polar(U0+1e-6*rng.normal(size=(n,n)))[0]]
    S,Sb=S_op_lower(H,n,rng,starts_extra=starts,restarts=60)
    ks=[kappa(H,polar_power(H,haar(n,rng))) for _ in range(20)]
    Shi=S_op_upper(H,n,150) if n<=16 else None
    W0=rng.normal(size=(n,n)); grid=np.geomspace(0.8,1.6,33)*2/S
    out=dict(n=n,rank=rk,k=k,x=x,seed=seed,c=c,lam=lam,lmin=lmin,S_lo=S,S_hi=Shi,
             restart_min_over_max=min(ks)/S,restart_frac_at_max=float(np.mean(np.array(ks)>S*(1-1e-6))),
             spike_share=float(lam*(vec(U0)@vec(Sb))**2/k/S),mu_ground=(ray_mu(H,Sb) if n<=16 else None))
    for tag,ns in (("ex",False),("ns",True)):
        i,eta,cs,Pd,t=scan(H,W0,grid,ns)
        out[tag]=dict(rc=eta*S/2,cos=cs,steps=t,
                      kd=(kappa(H,Pd)/S if Pd is not None else None),
                      resid=(fixed_resid(H,Pd) if Pd is not None else None),
                      mu=(ray_mu(H,Pd) if (Pd is not None and n<=16 and not ns) else None))
    return out
if __name__=="__main__":
    c=float(sys.argv[1]) if len(sys.argv)>1 else 3.0
    jobs=[(n,rk,x,s,c) for n in (4,6,8,12,16,24,32) for rk in ("full","quarter")
          for x in (0.0,0.5,1.0,1.5,2.0,3.0,5.0) for s in range(3)]
    jobs.sort(key=lambda j:-j[0]); t0=time.time()
    with Pool(4) as pool, open(f"muon_results_c{c:g}.jsonl","w") as f:
        for i,r in enumerate(pool.imap_unordered(job,jobs)):
            f.write(json.dumps(r)+"\n"); f.flush()
            if i%20==0: print(i,len(jobs),f"{time.time()-t0:.0f}s",flush=True)
