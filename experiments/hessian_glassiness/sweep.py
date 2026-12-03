"""Phase A: train (l_inf SD and GD) many small nets; Phase B: full glassiness analysis at checkpoints."""
import os
os.environ["OMP_NUM_THREADS"]="1"; os.environ["OPENBLAS_NUM_THREADS"]="1"; os.environ["MKL_NUM_THREADS"]="1"
import sys,json,time,itertools,numpy as np
from multiprocessing import Pool
ARCH=["mlp-tanh:8","mlp-tanh:16","mlp-tanh:32","mlp-tanh:12-12","mlp-relu:16","mlp-gelu:16",
      "mlp-linear:16","cnn:2","cnn:4","teacher:8","teacher:16"]
def trainjob(a):
    import train
    arch,opt,f,seed=a; tag=f"{arch.replace(':','_')}__{opt}_f{f}_s{seed}"
    out=f"runs/{tag}"
    if not os.path.exists(out+".json"):
        steps=3000 if opt=="linf" else 6000
        train.run(arch,opt,f,seed,steps,25 if opt=="linf" else 50,out)
    return tag
def pick(log,opt):
    ts=[d["t"] for d in log]
    key="r_inf" if opt=="linf" else "r_l2"
    on=next((d["t"] for d in log if d[key]>0.9),None)
    sel={"init":0,"last":ts[-1],"last2":ts[-2]}
    if on is not None: sel["onset"]=on
    if opt=="gd":
        for frac in (0.25,0.5,0.75): sel[f"mid{frac}"]=ts[int(frac*(len(ts)-1))]
    return sel
def anajob(a):
    import torch,lib,train
    tag,name,t=a
    J=json.load(open(f"runs/{tag}.json")); Z=np.load(f"runs/{tag}.npz")
    P=train.build(J["arch"],J["seed"]); w=torch.tensor(Z[str(t)])
    H=P.hess(w); l,g=P.grad(w); sg=np.sign(g.numpy()); sg[sg==0]=1
    rng=np.random.default_rng(hash((tag,t))%2**32)
    o=lib.analyze(H,rng,R=200,eta_scan=False,sdp=P.p<=700)
    s=o.pop("s_star")
    ev,V=np.linalg.eigh(H); Hp=(V*np.maximum(ev,0))@V.T
    op=lib.analyze(Hp,rng,R=100,eta_scan=True,sdp=False); op.pop("s_star")
    res=dict(tag=tag,arch=J["arch"],opt=J["opt"],f=J["f"],seed=J["seed"],eta=J["eta"],ckpt=name,t=t,loss=l,
             kappa_g=float(sg@H@sg),q_g=float(abs(sg@s)/len(s)),negmass=float(-ev[ev<0].sum()/ev[ev>0].sum()),
             **{k:float(v) for k,v in o.items()},**{"P_"+k:float(v) for k,v in op.items()})
    return res
if __name__=="__main__":
    phase=sys.argv[1]; os.makedirs("runs",exist_ok=True)
    jobs=[(a,"linf",f,s) for a in ARCH for f in (0.5,0.7,0.9) for s in (0,1)]
    jobs+=[(a,"gd",0.3,s) for a in ARCH for s in (0,)]
    if phase=="train":
        with Pool(4) as p:
            for i,t in enumerate(p.imap_unordered(trainjob,jobs)): print(i,len(jobs),t,flush=True)
    else:
        tags=[trainjob.__wrapped__ if False else None for _ in []]
        A=[]
        for arch,opt,f,s in jobs:
            tag=f"{arch.replace(':','_')}__{opt}_f{f}_s{s}"
            J=json.load(open(f"runs/{tag}.json"))
            for name,t in pick(J["log"],opt).items(): A.append((tag,name,t))
        done=set()
        if os.path.exists("analysis.jsonl"):
            for line in open("analysis.jsonl"): d=json.loads(line); done.add((d["tag"],d["ckpt"]))
        A=[a for a in A if (a[0],a[1]) not in done]
        t0=time.time()
        with Pool(4) as p, open("analysis.jsonl","a") as fo:
            for i,r in enumerate(p.imap_unordered(anajob,A)):
                fo.write(json.dumps(r)+"\n"); fo.flush(); print(i,len(A),f"{time.time()-t0:.0f}s",flush=True)
