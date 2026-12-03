import numpy as np
import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "sign_sweep"))
from sweep import spi, flip
from muon_lib import *
def run_sign(H,w0,eta,T=2000):
    w=w0.copy(); n0=np.linalg.norm(w0)
    for _ in range(T):
        g=H@w; wn=w-eta*np.abs(g).sum()*np.sign(g); nw=np.linalg.norm(wn)
        if nw>1e6*n0: return True,wn@w/nw/np.linalg.norm(w),np.sign(H@wn)
        if nw<1e-9*n0: return False,0,None
        w=wn
    return False,0,None
def run_mu(H,W0,eta,T=2000):
    n=W0.shape[0];W=W0.copy(); n0=np.linalg.norm(W0)
    for _ in range(T):
        P,nuc=polar(unvec(H@vec(W),n)); Wn=W-eta*nuc*P; nw=np.linalg.norm(Wn)
        if nw>1e6*n0: return True,np.sum(Wn*W)/nw/np.linalg.norm(W),polar(unvec(H@vec(Wn),n))[0]
        if nw<1e-9*n0: return False,0,None
        W=Wn
    return False,0,None
for c in (2.0,3.0):
  for p in (200,):
    for seed in range(3):
        rng=np.random.default_rng([p,seed])
        A=rng.normal(size=(p,p))/np.sqrt(p); J=(A+A.T)/np.sqrt(2); np.fill_diagonal(J,0); H=c*np.eye(p)+J
        S=max((lambda s:s@H@s)(flip(H,spi(H,rng.choice([-1.,1.],p)))) for _ in range(100))
        w0=rng.normal(size=p)
        for e in np.geomspace(0.7,1.6,49)*2/S:
            d,cs,s=run_sign(H,w0,e)
            if d: print(f"sign c={c} p={p} lmin={np.linalg.eigvalsh(H)[0]:.3f} rc={e*S/2:.3f} cos(w_t+1,w_t)={cs:+.3f} kappa(sign Hw)*eta/2={s@H@s*e/2:.3f} fixed={np.array_equal(np.sign(H@s),s)}");break
  for n in (12,):
    for seed in range(3):
        rng=np.random.default_rng([n,seed]); H,_=make_H(n,0.0,n,rng,c=c)
        S,_=S_op_lower(H,n,rng,restarts=30); W0=rng.normal(size=(n,n))
        for e in np.geomspace(0.7,1.6,33)*2/S:
            d,cs,P=run_mu(H,W0,e)
            if d: print(f"muon c={c} n={n} lmin={np.linalg.eigvalsh(H)[0]:.3f} rc={e*S/2:.3f} cos={cs:+.3f} kappa*eta/2={kappa(H,P)*e/2:.3f} resid={fixed_resid(H,P):.3f}");break
