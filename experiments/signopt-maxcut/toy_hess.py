"""Run the spiked-SK comparison on Hessians of toy networks.
Model: tanh MLP 8-16-16-1 (433 params, same size as the 432-param EoS model), random teacher,
n training points in {16, 64, 256, 1024}. Matrix: Gauss-Newton G = J^T J / n (PSD, = Hessian at zero loss),
at init and after training (Adam, 3000 steps). rank(G) <= n, so n is the glassiness knob.
Writes results/toy_hess.jsonl."""
import os; os.environ["OPENBLAS_NUM_THREADS"]="1"; os.environ["OMP_NUM_THREADS"]="1"
import numpy as np, json, time, sys, torch
from multiprocessing import Pool
from lib import *
torch.set_default_dtype(torch.float64); torch.set_num_threads(1)
T=3000
SH=[(16,8),(16,),(16,16),(16,),(1,16),(1,)]; SZ=[int(np.prod(s)) for s in SH]; P=sum(SZ)
def unflat(w):
    out,i=[],0
    for s,n in zip(SH,SZ): out.append(w[i:i+n].reshape(s)); i+=n
    return out
def f(w,X):
    a=unflat(w); h=torch.tanh(X@a[0].T+a[1]); h=torch.tanh(h@a[2].T+a[3]); return (h@a[4].T+a[5]).squeeze(-1)
def hess_pair(n,seed):
    g=torch.Generator().manual_seed(seed)
    X=torch.randn(n,8,generator=g); wt=torch.cat([torch.randn(k,generator=g)/np.sqrt(s[-1]) for s,k in zip(SH,SZ)])
    y=f(wt,X)+0.1*torch.randn(n,generator=g)
    w=torch.cat([torch.randn(k,generator=g)/np.sqrt(s[-1]) for s,k in zip(SH,SZ)])
    def ggn(w):
        J=torch.autograd.functional.jacobian(lambda v:f(v,X),w); return (J.T@J/n).numpy()
    G0=ggn(w); w=w.clone().requires_grad_(True); opt=torch.optim.Adam([w],lr=3e-3)
    for _ in range(3000):
        opt.zero_grad(); L=0.5*((f(w,X)-y)**2).mean(); L.backward(); opt.step()
    return {"init":G0,"trained":ggn(w.detach())}, float(L)
def analyze(H,E,rng):
    p=len(H); R=lambda: rng.choice([-1.,1.],p); heur={}
    k=[kappa(H,spi(H,R())) for _ in range(20)]; heur["SPI (1 start)"]=np.mean(k); heur["SPI best-of-20"]=max(k)
    heur["greedy (1 start)"]=np.mean([kappa(H,greedy(H,R())) for _ in range(20)])
    k=[kappa(H,greedy(H,spi(H,R()))) for _ in range(100)]; heur["SPI+greedy (1 start)"]=np.mean(k); heur["SPI+greedy best-of-100"]=max(k)
    ev,V=np.linalg.eigh(H); heur["SPI from top eigvec"]=kappa(H,spi(H,np.sign(V[:,-1])+0.))
    heur["SA 200 sweeps (1 run)"]=np.mean([kappa(H,anneal(H,rng,200)) for _ in range(3)])
    sa=[anneal(H,rng,2000) for _ in range(2)]; heur["SA 2000 sweeps best-of-2"]=max(kappa(H,s) for s in sa)
    sg,mg,sdp=gw(H,rng); heur["GW best-of-200"]=kappa(H,sg); heur["GW (1 rounding)"]=mg
    Sref=max(heur.values()); w0=rng.normal(size=p); opt={}
    for n,sp in OPTS.items():
        e,s,nm,fl=find_edge(H,sp,E[n]/Sref,w0,rng,T)
        opt[n]=dict(eta_c=e,flip=fl,kdiv=(kappa(H,s) if s is not None else None),nonmono=nm)
    Sref=max(list(heur.values())+[o["kdiv"] for o in opt.values() if o["kdiv"]])
    sbest=max(sa,key=lambda s:kappa(H,s))
    for n,o in opt.items():
        o["q_thr"]=E[n]/(o["eta_c"]*Sref) if o["eta_c"] else None
        o["q_dir"]=o["kdiv"]/Sref if o["kdiv"] else None
    erank=float(ev.clip(0).sum()**2/(ev.clip(0)**2).sum())
    return dict(S_ref=Sref,SDP=sdp,glass=1-ev[-1]*(V[:,-1]@sbest)**2/Sref,erank=erank,
                heur={k:v/Sref for k,v in heur.items()},opt=opt)
def job(a):
    n,seed,E=a; t0=time.time(); Hs,L=hess_pair(n,seed); out=[]
    for which,H in Hs.items():
        H=(H+H.T)/2; H=H/np.abs(np.diag(H)).mean()
        r=analyze(H,E,np.random.default_rng([n,seed,len(which)]))
        r.update(n=n,seed=seed,which=which,p=P,final_loss=L,sec=time.time()-t0); out.append(r)
    return out
if __name__=="__main__":
    E=json.load(open("results/edges.json"))["100"]
    jobs=[(n,s,E) for n in (1024,256,64,16) for s in range(2)]
    with Pool(int(os.environ.get("NPROC",4))) as pool, open("results/toy_hess.jsonl","a") as fo:
        for rr in pool.imap_unordered(job,jobs):
            for r in rr: fo.write(json.dumps(r)+"\n"); fo.flush(); print(r["n"],r["seed"],r["which"],"glass %.2f erank %.1f"%(r["glass"],r["erank"]),f"{r['sec']:.0f}s",flush=True)
