"""Train a small net with l_inf steepest descent (w -= eta*||g||_1*sign(g)) or GD; track S_inf and save checkpoints."""
import sys,json,time,numpy as np,torch,lib
def build(arch,seed):
    torch.manual_seed(seed)
    kind,_,rest=arch.partition(":")
    if kind=="cnn":
        X,Y,y=lib.digits_img(seed=0); c=int(rest or 4); m=lib.CNN(c)
    elif kind=="teacher":
        X,Y,y=lib.teacher(seed=0); w=[int(x) for x in rest.split("-")]; m=lib.mlp(10,w,3,"tanh")
    else:   # mlp-<act>:w1-w2
        act=kind.split("-")[1]; w=[int(x) for x in rest.split("-")]; X,Y,y=lib.digits(); m=lib.mlp(10,w,10,act)
    return lib.Problem(m,X,Y,labels=y)
def track(P,w,rng,s_prev):
    H=P.hess(w); ev=np.linalg.eigvalsh(H)
    Hp=H  # S_inf of full H
    extra=[s_prev] if s_prev is not None else []
    S,V=lib.local_opts(H,12,rng,extra); i=int(np.argmax(V))
    return H,ev,S[i],V[i]
def run(arch,opt,f,seed,steps,every,out):
    P=build(arch,seed); rng=np.random.default_rng(seed); w=P.w0.clone()
    H,ev,s,S0=track(P,w,rng,None)
    lam0=ev[-1]
    eta=f*2/S0 if opt=="linf" else f*2/lam0
    log=[];ck={}
    t0=time.time()
    for t in range(steps+1):
        if t%every==0:
            H,ev,s,S=track(P,w,rng,s)
            l,gg=P.grad(w); sg=np.sign(gg.numpy()); sg[sg==0]=1
            log.append(dict(t=t,loss=l,kappa_g=float(sg@H@sg),lam1=ev[-1],lmin=ev[0],Sinf=S,
                            r_inf=eta*S/2, r_l2=eta*ev[-1]/2, negmass=-ev[ev<0].sum()/ev[ev>0].sum()))
            ck[t]=w.numpy().copy()
            if t%(every*20)==0: print(arch,opt,f,seed,t,f"loss {l:.4g} etaS/2 {eta*S/2:.3f} etal1/2 {eta*ev[-1]/2:.3f} {time.time()-t0:.0f}s",flush=True)
            if not np.isfinite(l): break
        l,g=P.grad(w)
        if opt=="linf": w=w-eta*g.abs().sum()*torch.sign(g)
        else: w=w-eta*g
    np.savez_compressed(out+".npz",**{str(k):v for k,v in ck.items()})
    json.dump(dict(arch=arch,opt=opt,f=f,seed=seed,eta=eta,p=P.p,log=log),open(out+".json","w"))
if __name__=="__main__":
    arch,opt,f,seed,steps,every,out=sys.argv[1:]
    run(arch,opt,float(f),int(seed),int(steps),int(every),out)
