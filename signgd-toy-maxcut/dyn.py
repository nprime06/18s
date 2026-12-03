import numpy as np, torch
from torch.func import grad, jvp
torch.set_default_dtype(torch.float64)
def hess(model,w):
    return torch.autograd.functional.hessian(model.loss,w,vectorize=True).numpy()
def run(model,eta,T,track_every=10,warm=0):
    gf=grad(model.loss); w=model.w0.clone(); gp=None; tr=[]
    hvp=lambda w,v: jvp(gf,(w,),(v,))[1]
    for t in range(T+1):
        g=gf(w)
        if t%track_every==0 or t==T:
            L=model.loss(w).item(); row=[t,L]
            for s in (torch.sign(g), torch.sign(g-gp) if gp is not None else torch.sign(g)):
                row.append(float(s@hvp(w,s))*eta/2)
            tr.append(row)
            if not np.isfinite(L) or L>1e8: return w,np.array(tr),False,g,gp
        if t==T: break
        gp=g; et=eta*min(1.0,(t+1)/warm) if warm else eta; w=w-et*g.abs().sum()*torch.sign(g)
    return w,np.array(tr),True,g,gp
