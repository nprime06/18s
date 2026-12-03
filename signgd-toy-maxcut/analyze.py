import json,sys,numpy as np
from scipy.stats import spearmanr,pearsonr
R=[json.loads(l) for f in sys.argv[1:] for l in open(f)]
ok=[r for r in R if r['ok']]
eos=[r for r in ok if 0.85<=r['eta_klock']<=1.15 and r['osc_rel']>1e-6 and r['L']>1e-10]
print(f"runs {len(R)}  finite {len(ok)}  EoS {len(eos)}")
fam=lambda r:r['kind']
print("\nper model (EoS runs): n, #EoS/#runs, median gap_lock, median eta*S/2, median glassy1=1-spike1, ls_mean, sdp_ratio, rc_static-1, solved")
models=sorted(set(r['model'] for r in R),key=lambda m:(next(r['n'] for r in R if r['model']==m)))
for m in models:
    A=[r for r in R if r['model']==m]; E=[r for r in eos if r['model']==m]
    if not E: print(f"{m:18s} n={A[0]['n']:5d} EoS 0/{len(A)}"); continue
    md=lambda k:np.median([r[k] for r in E if r.get(k) is not None]) if any(r.get(k) is not None for r in E) else np.nan
    solved=np.mean([r['gap_lock']<1e-9 for r in E])
    print(f"{m:18s} n={A[0]['n']:5d} EoS {len(E):2d}/{len(A):2d} gap {md('gap_lock'):.3f} etaS {md('eta_S'):.3f} glassy1 {1-md('spike1'):.2f} ls {md('ls_mean'):.3f} sdp {md('sdp_ratio'):.3f} rc-1 {md('rc_static')-1:.3f} solved {solved:.2f}")
X=lambda k:np.array([r.get(k,np.nan) if r.get(k) is not None else np.nan for r in eos])
g=X('gap_lock')
print("\nSpearman / Pearson of gap_lock with candidate glassiness measures (EoS runs):")
for k,f in [('glassy1',lambda:1-X('spike1')),('glassy3',lambda:1-X('spike3')),('ls_mean',lambda:X('ls_mean')),('ls_med',lambda:X('ls_med')),
            ('1-ls_hit',lambda:1-X('ls_hit')),('log ls_nopt',lambda:np.log(X('ls_nopt'))),('round_eig',lambda:X('round_eig')),('round_eig_flip',lambda:X('round_eig_flip')),
            ('sdp_ratio-1',lambda:X('sdp_ratio')-1),('rc_static-1',lambda:X('rc_static')-1),('log n',lambda:np.log(X('n'))),('r',lambda:X('r')),('n_lam_gt10',lambda:X('n_lam_gt10'))]:
    x=f(); mask=np.isfinite(x)&np.isfinite(g)
    if mask.sum()<5: continue
    print(f"  {k:15s} N={mask.sum():3d} spearman {spearmanr(x[mask],g[mask])[0]:+.2f}  pearson {pearsonr(x[mask],g[mask])[0]:+.2f}")
# within-size-class
for lab,cond in [('n<=26 (exact S)',lambda r:r['S_exact']),('n>26',lambda r:not r['S_exact'])]:
    E=[r for r in eos if cond(r)]
    if len(E)<5: continue
    gg=np.array([r['gap_lock'] for r in E])
    print(f"\n{lab}: N={len(E)} median gap {np.median(gg):.3f}; frac solved exactly {np.mean(gg<1e-9):.2f}")
    for k in ('spike1','ls_mean','rc_static'):
        x=np.array([r.get(k) if r.get(k) is not None else np.nan for r in E],float); x=1-x if k=='spike1' else (x-1 if k=='rc_static' else x)
        mk=np.isfinite(x)
        print(f"   {k}: spearman {spearmanr(x[mk],gg[mk])[0]:+.2f}")
# binned table like RESULTS.md
gl=1-X('spike1'); print("\nbinned by glassy1 = 1 - lam1 (v1.s*)^2/S:")
for lo,hi in [(0,.2),(.2,.4),(.4,.6),(.6,.8),(.8,1.01)]:
    mk=(gl>=lo)&(gl<hi)
    if mk.sum(): print(f"  [{lo:.1f},{hi:.1f}) N={mk.sum():3d} median gap {np.median(g[mk]):.3f}  IQR {np.percentile(g[mk],25):.3f}-{np.percentile(g[mk],75):.3f}")
ls=X('ls_mean'); print("binned by local-search deficit ls_mean:")
for lo,hi in [(0,.01),(.01,.03),(.03,.06),(.06,.1),(.1,1)]:
    mk=(ls>=lo)&(ls<hi)
    if mk.sum(): print(f"  [{lo:.2f},{hi:.2f}) N={mk.sum():3d} median gap {np.median(g[mk]):.3f}")
# partial Spearman controlling for r and log n (rank-regress out)
from scipy.stats import rankdata
def resid(y,Z):
    Z=np.column_stack([np.ones(len(y))]+[rankdata(z) for z in Z]); b=np.linalg.lstsq(Z,rankdata(y),rcond=None)[0]; return rankdata(y)-Z@b
print("\npartial Spearman (controls: r, log n), and within-model Spearman pooled (mean over models with >=6 EoS runs):")
models_e=sorted(set(r['model'] for r in eos))
for k,f in [('glassy1',lambda:1-X('spike1')),('glassy3',lambda:1-X('spike3')),('1-ls_hit',lambda:1-X('ls_hit')),('log ls_nopt',lambda:np.log(X('ls_nopt'))),
            ('n_lam_gt10',lambda:X('n_lam_gt10')),('sdp_ratio-1',lambda:X('sdp_ratio')-1),('rc_static-1',lambda:X('rc_static')-1),('round_eig_flip',lambda:X('round_eig_flip'))]:
    x=f(); mk=np.isfinite(x)
    p=np.corrcoef(resid(x[mk],[X('r')[mk],np.log(X('n')[mk])]),resid(g[mk],[X('r')[mk],np.log(X('n')[mk])]))[0,1]
    w=[]
    for m in models_e:
        mm=np.array([r['model']==m for r in eos])&mk
        if mm.sum()>=6 and np.std(x[mm])>0 and np.std(g[mm])>0: w.append(spearmanr(x[mm],g[mm])[0])
    print(f"  {k:15s} partial {p:+.2f}   within-model mean {np.mean(w):+.2f} over {len(w)} models")
print("\ngap vs r (median over EoS runs):")
for rr in sorted(set(X('r'))):
    mk=X('r')==rr; print(f"  r={rr:.2f} N={mk.sum():3d} gap {np.median(g[mk]):.3f}  eta*S/2 {np.median(X('eta_S')[mk]):.3f}  eta*k_lock/2 {np.median(X('eta_klock')[mk]):.3f}")
print("\nlocked s == sign(g)? median frac agree:",np.median(X('sd_eq_sg')),"  sd already SPI fixed point:",np.mean(X('sd_fixed')))
print("osc_rel median",np.median(X('osc_rel')),"IQR",np.percentile(X('osc_rel'),[25,75]))
