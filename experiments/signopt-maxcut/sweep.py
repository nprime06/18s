"""Sign-family optimizers vs classic Max-Cut heuristics on spiked SK. Writes results/sweep.jsonl."""
import os; os.environ["OPENBLAS_NUM_THREADS"]="1"; os.environ["OMP_NUM_THREADS"]="1"
import numpy as np, json, time, sys
from multiprocessing import Pool
from lib import *
T=3000; KINDS=("flat","quarter"); XS=(0.0,0.75,1.25,2.0,5.0); SEEDS=range(3)
PS=tuple(int(a) for a in sys.argv[1].split(",")) if len(sys.argv)>1 else (100,300,1000)

def calib(p):
    rng=np.random.default_rng([p,999]); H,u,lam=spiked_sk(p,"flat",20.0,rng)
    S=max(kappa(H,anneal(H,rng,sweeps=500)) for _ in range(2))
    return p,{n:calibrate(H,S,sp,rng,T) for n,sp in OPTS.items()}

def calib1(n):
    p=100; rng=np.random.default_rng([p,999]); H,u,lam=spiked_sk(p,"flat",20.0,rng)
    S=max(kappa(H,anneal(H,rng,sweeps=500)) for _ in range(2))
    return calibrate(H,S,OPTS[n],np.random.default_rng(1),T)

def job(a):
    p,kind,x,seed,E=a; t0=time.time()
    rng=np.random.default_rng([p,KINDS.index(kind),int(x*100),seed])
    H,u,lam=spiked_sk(p,kind,x,rng); R=lambda: rng.choice([-1.,1.],p)
    heur={}
    k=[kappa(H,spi(H,R())) for _ in range(20)]; heur["SPI (1 start)"]=np.mean(k); heur["SPI best-of-20"]=max(k)
    heur["greedy (1 start)"]=np.mean([kappa(H,greedy(H,R())) for _ in range(20)])
    k=[kappa(H,greedy(H,spi(H,R()))) for _ in range(100)]; heur["SPI+greedy (1 start)"]=np.mean(k); heur["SPI+greedy best-of-100"]=max(k)
    heur["SPI from top eigvec"]=kappa(H,spi(H,np.sign(np.linalg.eigh(H)[1][:,-1])+0.))
    heur["SA 200 sweeps (1 run)"]=np.mean([kappa(H,anneal(H,rng,200)) for _ in range(3)])
    sa=[anneal(H,rng,2000) for _ in range(2)]; heur["SA 2000 sweeps best-of-2"]=max(kappa(H,s) for s in sa)
    sg,mg,sdp=gw(H,rng); heur["GW best-of-200"]=kappa(H,sg); heur["GW (1 rounding)"]=mg
    Sref=max(heur.values()); w0=rng.normal(size=p); opt={}
    for n,sp in OPTS.items():
        if not np.isfinite(E[n]): continue
        e,s,nm,fl=find_edge(H,sp,E[n]/Sref,w0,rng,T)
        fp=float((np.sign(H@s)==s).mean()) if s is not None else None
        opt[n]=dict(eta_c=e,flip=fl,fixedpt=fp,kdiv=(kappa(H,s) if s is not None else None),
                    kdiv_greedy=(kappa(H,greedy(H,s)) if s is not None else None),nonmono=nm)
    allk=list(heur.values())+[o["kdiv"] for o in opt.values() if o["kdiv"]]+[o["kdiv_greedy"] for o in opt.values() if o["kdiv_greedy"]]
    Sref=max(allk); sbest=max(sa,key=lambda s:kappa(H,s))
    for n,o in opt.items():
        o["q_thr"]=E[n]/(o["eta_c"]*Sref) if o["eta_c"] else None
        o["q_dir"]=o["kdiv"]/Sref if o["kdiv"] else None
    return dict(p=p,kind=kind,x=x,seed=seed,lam=lam,S_ref=Sref,SDP=sdp,
                glass=1-lam*(u@sbest)**2/Sref,heur={k:v/Sref for k,v in heur.items()},opt=opt,sec=time.time()-t0)

if __name__=="__main__":
    os.makedirs("results",exist_ok=True)
    # edge constants are scale-free in p (checked: signGD 2.01, HB 2(1+b), Signum 2(1+b)/(1-b)); calibrate once at p=100
    if os.path.exists("results/edges.json"): E0=json.load(open("results/edges.json"))["100"]
    else:
        from functools import partial
        names=list(OPTS)
        def one(n): return n
        with Pool(4) as pool: E0=dict(zip(names,pool.map(calib1,names)))
    E={p:E0 for p in PS}
    json.dump({100:E0},open("results/edges.json","w"),indent=1); print(json.dumps(E,indent=1),flush=True)
    jobs=[(p,k,x,s,E[p]) for p in PS for k in KINDS for x in XS for s in SEEDS]; jobs.sort(key=lambda j:-j[0])
    t0=time.time()
    with Pool(4) as pool, open("results/sweep.jsonl","a") as f:
        for i,r in enumerate(pool.imap_unordered(job,jobs)):
            f.write(json.dumps(r)+"\n"); f.flush(); print(i,len(jobs),r["p"],r["kind"],r["x"],f"{time.time()-t0:.0f}s",flush=True)
