"""Toy models as flat-parameter losses (torch float64, full batch, MSE)."""
import numpy as np, torch
torch.set_default_dtype(torch.float64)
def _split(w,shapes):
    out=[];i=0
    for sh in shapes:
        k=int(np.prod(sh)); out.append(w[i:i+k].reshape(sh)); i+=k
    return out
class Model:
    def __init__(s,name,shapes,fwd,X,Y,init):
        s.name,s.shapes,s.fwd,s.X,s.Y,s.w0=name,shapes,fwd,X,Y,init
        s.n=sum(int(np.prod(sh)) for sh in shapes)
    def loss(s,w):
        P=_split(w,s.shapes); return 0.5*((s.fwd(P,s.X)-s.Y)**2).sum(-1).mean()
def _init(shapes,scale,g):
    return torch.cat([scale[i]*torch.randn(int(np.prod(sh)),generator=g) for i,sh in enumerate(shapes)])
def make(kind,seed=0,**k):
    g=torch.Generator().manual_seed(seed); R=lambda *sh:torch.randn(*sh,generator=g)
    if kind=="diaglin":          # f = <u*v, x>
        d,N=k["d"],k.get("N",None) or 2*k["d"]
        X=R(N,d); b=torch.zeros(d); b[:max(1,d//4)]=R(max(1,d//4)).abs()+0.5; Y=(X@b)[:,None]
        sh=[(d,),(d,)]; fwd=lambda P,X:(X@(P[0]*P[1]))[:,None]
        return Model(f"diaglin{d}",sh,fwd,X,Y,_init(sh,[k.get("a",.1)]*2,g))
    if kind=="deeplin":          # W_L...W_1 x
        d,h,m,L,N=k["d"],k["h"],k["m"],k["L"],k.get("N",64)
        X=R(N,d); T=R(m,d)/np.sqrt(d)*2; Y=X@T.T
        dims=[d]+[h]*(L-1)+[m]; sh=[(dims[i+1],dims[i]) for i in range(L)]
        def fwd(P,X):
            Z=X
            for W in P: Z=Z@W.T
            return Z
        return Model(f"deeplin_L{L}h{h}",sh,fwd,X,Y,_init(sh,[k.get("a",.5)/np.sqrt(dims[i]) for i in range(L)],g))
    if kind=="matfac":           # U V^T ~ M (rank r*)
        m,n_,r,rs=k["m"],k["n_"],k["r"],k.get("rs",2)
        M=R(m,rs)@R(rs,n_)/np.sqrt(rs)
        sh=[(m,r),(n_,r)]; X=torch.zeros(1,1); Y=M.reshape(1,-1)
        fwd=lambda P,X:(P[0]@P[1].T).reshape(1,-1)/1.0
        mod=Model(f"matfac{m}x{n_}r{r}",sh,fwd,X,Y,_init(sh,[k.get("a",.2)]*2,g))
        mod.loss=lambda w,mod=mod:0.5*((fwd(_split(w,sh),X)-Y)**2).mean(); return mod
    if kind=="mlp":              # teacher-student 2-layer
        d,h,ht,N,act=k["d"],k["h"],k.get("ht",4),k.get("N",128),k.get("act","tanh")
        A=dict(tanh=torch.tanh,relu=torch.relu,gelu=torch.nn.functional.gelu)[act]
        X=R(N,d); Wt=R(ht,d)/np.sqrt(d)*2; at=R(ht)/np.sqrt(ht)*2; Y=(torch.tanh(X@Wt.T)@at)[:,None]
        sh=[(h,d),(h,),(1,h)]
        fwd=lambda P,X:A(X@P[0].T+P[1])@P[2].T
        return Model(f"mlp_{act}_d{d}h{h}",sh,fwd,X,Y,_init(sh,[1/np.sqrt(d),0.0,k.get("a",.5)/np.sqrt(h)],g))
    if kind in("digits_mlp","digits_cnn"):
        from sklearn.datasets import load_digits
        D=load_digits(); rs=np.random.default_rng(seed); ncls=k.get("ncls",10)
        idx=np.where(D.target<ncls)[0]; idx=rs.choice(idx,k.get("N",256),replace=False)
        Xn=D.data[idx]/16.0; Xn=Xn-Xn.mean(0); y=D.target[idx]
        if k.get("pca"):
            U,S_,Vt=np.linalg.svd(Xn,full_matrices=False); Xn=Xn@Vt[:k["pca"]].T/S_[0]*np.sqrt(len(Xn))
        X=torch.tensor(Xn); Y=torch.eye(ncls)[y]-1.0/ncls
        if kind=="digits_mlp":
            d,h=X.shape[1],k["h"]; A=dict(tanh=torch.tanh,relu=torch.relu)[k.get("act","tanh")]
            sh=[(h,d),(h,),(ncls,h)]
            fwd=lambda P,X:A(X@P[0].T+P[1])@P[2].T
            return Model(f"digits_mlp{'_pca'+str(k['pca']) if k.get('pca') else ''}_c{ncls}h{h}",sh,fwd,X,Y,_init(sh,[1/np.sqrt(d),0.0,k.get("a",.5)/np.sqrt(h)],g))
        c=k.get("c",4); Xi=X.reshape(-1,1,8,8)
        sh=[(c,1,3,3),(c,),(ncls,c*9)]
        def fwd(P,X):
            Z=torch.tanh(torch.nn.functional.conv2d(X,P[0],P[1]))        # 6x6
            Z=torch.nn.functional.avg_pool2d(Z,2).flatten(1)            # c*9
            return Z@P[2].T
        return Model(f"digits_cnn_c{c}",sh,fwd,Xi,Y,_init(sh,[1/3,0.0,k.get("a",.5)/np.sqrt(c*9)],g))
    raise ValueError(kind)
