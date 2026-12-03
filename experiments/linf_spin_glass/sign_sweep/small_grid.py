import numpy as np, sys, json
from pilot_lib import spi, flip
def diverges(H,w0,eta,T=3000):
    w=w0.copy(); n0=np.linalg.norm(w0)
    for _ in range(T):
        g=H@w; w=w-eta*np.abs(g).sum()*np.sign(g)
        nw=np.linalg.norm(w)
        if nw>1e6*n0: return True
        if nw<1e-10*n0: return False
    return False
def spike(kind,p,rng):
    if kind=="flat": u=rng.choice([-1.,1.],p)
    elif kind=="gauss": u=rng.normal(size=p)
    else:
        u=np.zeros(p); k=p//4; u[rng.choice(p,k,replace=False)]=rng.choice([-1.,1.],k)
    return u/np.linalg.norm(u)
P=0.7633; out=[]
for p in (100,200):
  for kind in ("flat","gauss","sparse4"):
    rng=np.random.default_rng(7)
    l1=np.mean([np.abs(spike(kind,p,rng)).sum()**2 for _ in range(50)])
    lstar=2*P*p/l1
    for x in (0.25,0.5,0.75,1.0,1.25,1.5,2.0,3.0):
      lam=x*lstar; rcs=[]
      for seed in range(3):
        A=rng.normal(size=(p,p))/np.sqrt(p); J=(A+A.T)/np.sqrt(2); np.fill_diagonal(J,0)
        u=spike(kind,p,rng); H=2.0*np.eye(p)+lam*np.outer(u,u)+J
        starts=[np.sign(u+1e-12*rng.normal(size=p)),np.sign(np.linalg.eigh(H)[1][:,-1])]+[rng.choice([-1.,1.],p) for _ in range(150)]
        S=max((lambda s:s@H@s)(flip(H,spi(H,s))) for s in starts)
        w0=rng.normal(size=p); lo,hi=0.5*2/S,3*2/S
        for _ in range(16):
            mid=np.sqrt(lo*hi)
            if diverges(H,w0,mid): hi=mid
            else: lo=mid
        rcs.append(lo*S/2)
      out.append(dict(p=p,kind=kind,lstar=lstar,x=x,lam=lam,rc=rcs))
      print(f"p={p} {kind:7s} lam*={lstar:5.2f} lam/lam*={x:4.2f} lam={lam:6.2f} r_c="+" ".join(f"{r:.3f}" for r in rcs),flush=True)
json.dump(out,open("grid.json","w"))
