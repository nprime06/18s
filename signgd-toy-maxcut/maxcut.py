"""Max-Cut / l_inf sharpness tools. S_inf(H) := max_{s in {+-1}^n} s^T H s (vertex max; equals the box max when diag(H)>=0)."""
import numpy as np
def kappa(H,s): return float(s@H@s)
def spi(H,s,maxit=1000):
    """sign power iteration s <- sign(Hs) until fixed point (or 2-cycle)."""
    for _ in range(maxit):
        t=np.sign(H@s); t[t==0]=s[t==0]
        if np.array_equal(t,s): break
        s=t
    return s
def flip(H,s):
    s=s.copy(); h=H@s; d=np.diag(H)
    while True:
        gain=-4*(s*h-d)
        j=int(np.argmax(gain))
        if gain[j]<=1e-12*(1+abs(s@h)): return s
        h-=2*s[j]*H[:,j]; s[j]*=-1
def _block(Hb):
    k=Hb.shape[0]
    S=1-2*((np.arange(2**k)[:,None]>>np.arange(k))&1).astype(float)
    return S,np.einsum('ij,jk,ik->i',S,Hb,S)
def exact(H):
    """Exact S_inf by split enumeration (fix s_0=+1). n<=28."""
    n=len(H); a=(n-1)//2; I=np.arange(1,1+a); J=np.arange(1+a,n)
    Sa,va=_block(H[np.ix_(I,I)]); Sb,vb=_block(H[np.ix_(J,J)])
    # s0=+1 contributions: H00 + 2 H0a.sa + 2 H0b.sb
    va=va+2*Sa@H[0,I]; vb=vb+2*Sb@H[0,J]
    best=-np.inf; arg=None; C=H[np.ix_(I,J)]
    for c0 in range(0,len(Sa),512):
        M=va[c0:c0+512,None]+vb[None,:]+2*(Sa[c0:c0+512]@C)@Sb.T
        i=np.unravel_index(np.argmax(M),M.shape)
        if M[i]>best: best=M[i]; arg=(c0+i[0],i[1])
    s=np.concatenate([[1.],Sa[arg[0]],Sb[arg[1]]]); best+=H[0,0]
    return float(best),s
def bm_sdp(H,rng,k=None,iters=600):
    """Burer-Monteiro for max tr(HX), diag X=1: returns primal value (lower bd on SDP), V, and a dual upper bound."""
    n=len(H); k=k or int(np.ceil(np.sqrt(2*n)))+1
    V=rng.normal(size=(n,k)); V/=np.linalg.norm(V,axis=1,keepdims=True)
    for _ in range(iters):   # block coordinate ascent (mixing method)
        G=H@V
        for _ in range(1):
            V=G-np.diag(H)[:,None]*V  # exclude self term
            V/=np.linalg.norm(V,axis=1,keepdims=True)+1e-300
            G=H@V
    prim=float(np.sum(V*(H@V)))
    # dual certificate: d_i = (H X)_ii, bound n*lmax(H-D)+sum d  (valid for any d)
    d=np.sum(V*(H@V),axis=1); best=np.inf
    for t in range(200):
        e,U=np.linalg.eigh(H-np.diag(d)); u=U[:,-1]; val=n*e[-1]+d.sum(); best=min(best,val)
        g=1-n*u*u; d-=0.05*abs(e[-1])/np.sqrt(t+1)*g/(np.linalg.norm(g)+1e-12)
    return prim,V,best
def search(H,rng,nrand=300,extra=()):
    """best-of-many SPI+greedy; returns S_lo, s*, list of local-max values from random starts."""
    n=len(H); vals=[]; best=-np.inf; bs=None
    e,U=np.linalg.eigh(H)
    starts=[np.sign(U[:,-1]+1e-15)]+[np.asarray(x,float) for x in extra]+[rng.choice([-1.,1.],n) for _ in range(nrand)]
    for i,s in enumerate(starts):
        s=flip(H,spi(H,s)); v=kappa(H,s)
        if i>=1+len(extra): vals.append(v)
        if v>best: best,bs=v,s
    return best,bs,np.array(vals),e,U
def gw_round(H,V,rng,m=200):
    best=-np.inf;bs=None
    for _ in range(m):
        s=np.sign(V@rng.normal(size=V.shape[1])); s[s==0]=1; s=flip(H,s); v=kappa(H,s)
        if v>best: best,bs=v,s
    return best,bs
def linf_sd_diverges(H,w0,eta,T=3000):
    w=w0.copy(); n0=np.linalg.norm(w0)
    for _ in range(T):
        g=H@w; w=w-eta*np.abs(g).sum()*np.sign(g); nw=np.linalg.norm(w)
        if nw>1e6*n0: return True
        if nw<1e-10*n0: return False
    return False
