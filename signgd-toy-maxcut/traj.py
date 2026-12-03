"""Direction: when does the gap form? Track locked s, kappa, S_inf (exact or best-of-search) along the EoS trajectory."""
import os,sys,json
os.environ["OMP_NUM_THREADS"]="1"
import numpy as np, torch
torch.set_num_threads(1)
from torch.func import grad
from models import make
from dyn import hess, run
from maxcut import *
import run_all as R
def traj(name,seed,r,T=5000,every=250):
    kind,kw,tier=R.SPECS[name]; m=make(kind,seed=seed,**kw); rng=np.random.default_rng(seed)
    H0=hess(m,m.w0); S0=search(H0,rng,nrand=30)[0]
    w,_,_,_,_=run(m,2/(20*S0),3000,10**9); Smin=search(hess(m,w),rng,nrand=30)[0]
    eta=2*r/Smin; gf=grad(m.loss); w=m.w0.clone(); gp=None; rows=[]; sprev=None; W=0.4*T
    for t in range(T+1):
        g=gf(w)
        if t%every==0 and gp is not None and t>0:
            et=eta*min(1,(t)/W); step=et*g.abs().sum()*torch.sign(g); H=hess(m,w-0.5*step)
            sd=np.sign((g-gp).numpy()); sd[sd==0]=1; sl=spi(H,sd.copy())
            S=exact(H)[0] if len(H)<=R.EXACT_N else search(H,rng,nrand=100,extra=(sd,))[0]
            ch=None if sprev is None else float(np.mean(sl!=sprev)*1 if abs(sl@sprev)<len(sl) else 0.0)
            rows.append(dict(t=t,eta_t=et,L=m.loss(w).item(),eta_klock=et*kappa(H,sl)/2,eta_S=et*S/2,gap=1-kappa(H,sl)/S,
                             frac_flip=None if sprev is None else float(min(np.mean(sl!=sprev),np.mean(sl!=-sprev)))))
            sprev=sl
        if t==T: break
        gp=g; et=eta*min(1.0,(t+1)/W); w=w-et*g.abs().sum()*torch.sign(g)
        if not torch.isfinite(w).all(): break
    return dict(model=name,seed=seed,r=r,eta=eta,rows=rows)
if __name__=="__main__":
    from multiprocessing import Pool
    jobs=[(nm,0,r) for nm in ('dig_mlp_h8','dig_pca16_h16','dig_cnn_c4','matfac20r5','mlp_tanh_d20h30','deeplin_L3') for r in (1.4,2.0)]
    with Pool(4) as p, open('results/traj.jsonl','w') as f:
        for d in p.starmap(traj,jobs): f.write(json.dumps(d)+"\n")
