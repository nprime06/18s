"""Sign-GD (l_inf steepest descent, w <- w - eta*||g||_1*sign(g)) at EoS on toy models.
At the end state (period-2 midpoint) measure the locked s and its Max-Cut gap 1 - kappa(s)/S_inf,
plus optimizer-independent glassiness measures of the Hessian."""
import os,sys,json,time
os.environ["OMP_NUM_THREADS"]="1"; os.environ["OPENBLAS_NUM_THREADS"]="1"; os.environ["MKL_NUM_THREADS"]="1"
import numpy as np, torch
torch.set_num_threads(1)
from models import make
from dyn import run, hess
from maxcut import *
EXACT_N=26
WARM=0.4
SPECS={ # name: (kind, kwargs, tier)
 'diaglin8':('diaglin',dict(d=8),0),'diaglin12':('diaglin',dict(d=12),0),
 'deeplin_L3':('deeplin',dict(d=3,h=2,m=2,L=3),0),'deeplin_L4':('deeplin',dict(d=2,h=2,m=2,L=4),0),
 'matfac5x4r2':('matfac',dict(m=5,n_=4,r=2),0),'matfac6x6r2':('matfac',dict(m=6,n_=6,r=2),0),'matfac4x4r3':('matfac',dict(m=4,n_=4,r=3,rs=3),0),
 'mlp_tanh_d3h4':('mlp',dict(d=3,h=4),0),'mlp_relu_d3h4':('mlp',dict(d=3,h=4,act='relu'),0),'mlp_tanh_d4h4':('mlp',dict(d=4,h=4),0),
 'dig_pca3_h3':('digits_mlp',dict(h=3,ncls=3,pca=3),0),'dig_pca4_h3':('digits_mlp',dict(h=3,ncls=3,pca=4),0),
 'diaglin100':('diaglin',dict(d=100),1),'deeplin_d10h10':('deeplin',dict(d=10,h=10,m=5,L=3),1),
 'matfac20r5':('matfac',dict(m=20,n_=20,r=5,rs=3),1),'matfac30r10':('matfac',dict(m=30,n_=30,r=10,rs=3),1),
 'mlp_tanh_d10h20':('mlp',dict(d=10,h=20),1),'mlp_relu_d10h20':('mlp',dict(d=10,h=20,act='relu'),1),'mlp_tanh_d20h30':('mlp',dict(d=20,h=30),1),
 'dig_pca16_h16':('digits_mlp',dict(h=16,pca=16),1),'dig_cnn_c4':('digits_cnn',dict(c=4),1),'dig_mlp_h8':('digits_mlp',dict(h=8),1),
 'dig_mlp_h32':('digits_mlp',dict(h=32),2),'matfac40r20':('matfac',dict(m=40,n_=40,r=20,rs=3),2),'mlp_tanh_d40h40':('mlp',dict(d=40,h=40),2),
}
def smax(H,rng,tier,extra=()):
    n=len(H); out={}
    lo,s_lo,vals,e,U=search(H,rng,nrand=(300 if tier<2 else 60),extra=extra)
    if n<=EXACT_N:
        S,s=exact(H); out.update(S=S,S_exact=True,sdp=None,sdp_ub=None)
    else:
        prim,V,ub=bm_sdp(H,rng,iters=(600 if tier<2 else 200))
        gw,sg=gw_round(H,V,rng,m=(200 if tier<2 else 50))
        S,s=(lo,s_lo) if lo>=gw else (gw,sg)
        out.update(S=S,S_exact=False,sdp=prim,sdp_ub=ub)
    return S,s,vals,e,U,out
def static_rc(H,S,rng):
    e,U=np.linalg.eigh(H); Hp=(U*np.clip(e,0,None))@U.T
    w0=rng.normal(size=len(H)); lo,hi=0.5*2/S,3*2/S
    for _ in range(14):
        mid=np.sqrt(lo*hi)
        if linf_sd_diverges(Hp,w0,mid): hi=mid
        else: lo=mid
    return lo*S/2
def job(a):
    try: return _job(a)
    except Exception as ex:
        nm,sd,r=a; return dict(model=nm,seed=sd,r=r,ok=False,err=repr(ex)[:200],kind=SPECS[nm][0],tier=SPECS[nm][2])
def _job(a):
    name,seed,r=a; kind,kw,tier=SPECS[name]
    rng=np.random.default_rng([seed,int(r*1000)])
    m=make(kind,seed=seed,**kw); t0=time.time()
    # calibration: small-eta run to (near) a minimum; S_min sets the eta scale
    H0=hess(m,m.w0); S0=search(H0,rng,nrand=30)[0]
    w,_,_,_,_=run(m,2/(20*max(S0,1e-3)),3000 if tier<2 else 2000,10**9)
    Hm=hess(m,w); Smin=search(Hm,rng,nrand=30)[0]
    eta=2*r/Smin; T=5000 if tier<2 else 3000
    w,tr,ok,g,gp=run(m,eta,T,50,warm=WARM*T)
    rec=dict(model=name,kind=kind,n=m.n,tier=tier,seed=seed,r=r,eta=eta,Smin=Smin,ok=bool(ok and torch.isfinite(w).all()))
    if not rec['ok']: rec['t']=time.time()-t0; return rec
    step=eta*g.abs().sum()*torch.sign(g); wm=w-0.5*step
    H=hess(m,wm); n=len(H)
    sd=np.sign((g-gp).numpy()); sd[sd==0]=1; sg=np.sign(g.numpy()); sg[sg==0]=1
    sl=spi(H,sd.copy())
    S,s_star,vals,e,U,out=smax(H,rng,tier,extra=(sd,))
    rec.update(out)
    k_sd,k_l=kappa(H,sd),kappa(H,sl)
    last=tr[-20:]
    v1=U[:,-1]; sv=np.sign(v1+1e-15)
    proj=(U.T@s_star)**2*e
    rec.update(
      L=float(last[-1,1]), osc_rel=float(step.norm()/ (w.norm()+1e-12)),
      k_sdg_trace_mean=float(last[:,3].mean()), k_sdg_trace_sd=float(last[:,3].std()),
      eta_ksd=eta*k_sd/2, eta_klock=eta*k_l/2, eta_S=eta*S/2, sd_fixed=bool(np.array_equal(sl,sd)),
      sd_eq_sg=float(np.mean(sd==sg)),
      gap_lock=1-k_l/S, gap_sd=1-k_sd/S,
      # glassiness (optimizer-independent)
      spike1=float(proj[-1]/S), spike3=float(proj[-3:].sum()/S),
      round_eig=1-kappa(H,sv)/S, round_eig_flip=1-kappa(H,flip(H,spi(H,sv)))/S,
      ls_mean=float(1-vals.mean()/S), ls_med=float(1-np.median(vals)/S), ls_hit=float(np.mean(vals>=S*(1-1e-9))),
      ls_nopt=int(len(np.unique(np.round(vals/S,9)))),
      lam1=float(e[-1]), lam2=float(e[-2]), lammin=float(e[0]), trH=float(np.trace(H)),
      n_lam_gt10=int((e>0.1*e[-1]).sum()), neg_diag=float(np.mean(np.diag(H)<0)),
      overlap_lock_star=float(abs(sl@s_star)/n),
    )
    if out.get('sdp'): rec['sdp_ratio']=out['sdp']/S; rec['sdp_ub_ratio']=out['sdp_ub']/S
    if n<=700: rec['rc_static']=static_rc(H,S,rng)
    rec['t']=time.time()-t0
    return rec
if __name__=="__main__":
    from multiprocessing import Pool
    tiers=[int(x) for x in sys.argv[1].split(',')]; out=sys.argv[2]
    rs=[1.05,1.2,1.4,1.7,2.0,2.6]
    jobs=[(nm,sd,r) for nm,(k,kw,t) in SPECS.items() if t in tiers for sd in range(3 if t==0 else 2 if t==1 else 1) for r in (rs if t<2 else rs[::2])]
    done=set()
    if os.path.exists(out): done={(d['model'],d['seed'],d['r']) for d in map(json.loads,open(out))}
    jobs=[j for j in jobs if j not in done]
    jobs.sort(key=lambda j:-SPECS[j[0]][2])
    t0=time.time()
    with Pool(4) as pool, open(out,"a") as f:
        for i,rec in enumerate(pool.imap_unordered(job,jobs)):
            f.write(json.dumps(rec)+"\n"); f.flush()
            print(i,len(jobs),rec['model'],rec['r'],rec['ok'],'%.0fs'%(time.time()-t0),
                  ('gap_lock=%.3f etaklock=%.3f etaS=%.3f'%(rec['gap_lock'],rec['eta_klock'],rec['eta_S']) if rec['ok'] else ''),flush=True)
