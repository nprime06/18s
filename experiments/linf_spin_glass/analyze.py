"""Summaries for RESULTS.md. Usage: python analyze.py  (reads *.jsonl in this folder)."""
import json, numpy as np, collections, os
D=os.path.dirname(os.path.abspath(__file__))
def load(f):
    f=f if os.path.isabs(f) else os.path.join(D,f)
    return [json.loads(l) for l in open(f)] if os.path.exists(f) else []
def med(v): v=[x for x in v if x is not None and np.isfinite(x)]; return np.median(v) if v else np.nan
print("== Muon (exact polar) ==")
for c in (3,2):
    R=load(f"muon/muon_results_c{c}.jsonl")
    if not R: continue
    print(f"\n-- c={c}: {len(R)} runs, lmin<0 in {sum(r['lmin']<0 for r in R)}")
    ns=sorted({r['n'] for r in R}); xs=sorted({r['x'] for r in R})
    for rk in ("full","quarter"):
        for tag in ("ex","ns"):
            print(f"median r_c [{tag}] rank={rk}; rows n, cols x/x*=",xs)
            for n in ns:
                print(f"  n={n:3d}"," ".join(f"{med([r[tag]['rc'] for r in R if r['n']==n and r['rank']==rk and r['x']==x]):.3f}" for x in xs))
    ex=[r['ex'] for r in R if r['ex']['cos'] is not None]
    print("exact: period-2 at divergence (cos<-0.99):",np.mean([e['cos']<-0.99 for e in ex]).round(3),
          " fixed-point resid median/max:",med([e['resid'] for e in ex]).round(4),np.max([e['resid'] for e in ex]).round(4))
    print("exact: kappa(S_div)/S_lo median, 5th pct:",med([e['kd'] for e in ex]).round(4),np.percentile([e['kd'] for e in ex],5).round(4))
    print("exact: overshoot r_c*S_lo/... eta_c*kappa(S_div)/2 median:",med([r['ex']['rc']*r['ex']['kd'] for r in R if r['ex']['kd']]).round(4))
    nsd=[r['ns'] for r in R if r['ns']['cos'] is not None]
    print("NS: period-2 frac:",np.mean([e['cos']<-0.99 for e in nsd]).round(3)," resid median:",med([e['resid'] for e in nsd]).round(4),
          " median r_c ns/ex:",med([r['ns']['rc']/r['ex']['rc'] for r in R]).round(3))
    mu=[r['ex']['mu'] for r in R if r['ex']['mu'] is not None]; mg=[r['mu_ground'] for r in R if r['mu_ground'] is not None]
    print("mu_max(S_div) range:",np.min(mu).round(3),np.max(mu).round(3)," mu_ground range:",np.min(mg).round(3),np.max(mg).round(3))
    print("restart spread min/max by n:",{n:round(med([r['restart_min_over_max'] for r in R if r['n']==n and r['x']==0]),3) for n in ns})
    print("S_hi/S_lo by n (x=0):",{n:round(med([r['S_hi']/r['S_lo'] for r in R if r['n']==n and r['x']==0 and r['S_hi']]),3) for n in ns if n<=16})
    print("E_glass/n at x=0, c subtracted:",{n:round(med([(r['S_lo']-c*n)/n for r in R if r['n']==n and r['x']==0]),3) for n in ns})
    g=np.array([1-r['spike_share'] for r in R]); y=np.array([r['ex']['rc']-1 for r in R]); ok=np.isfinite(y)
    print("corr(r_c-1, glassy share):",np.corrcoef(g[ok],y[ok])[0,1].round(3))
    for lo,hi in ((0,.2),(.2,.4),(.4,.6),(.6,.8),(.8,1.01)):
        m=(g>=lo)&(g<hi)&ok; print(f"   glassy {lo}-{hi}: n={m.sum():3d} median r_c-1={np.median(y[m]) if m.any() else np.nan:.3f}")
print("\n== Sign descent extension ==")
R=load("sign_sweep/sign_ext_results.jsonl")
if R:
    O=load("sign_sweep/results.jsonl")
    kinds=("flat","gauss","half","quarter","eighth"); xs=(0.0,0.5,0.75,1.0,1.25,1.5,2.0,3.0,5.0)
    for c in (2.0,3.0):
        print(f"\n-- c={c}  (median r_c; rows p/kind, cols x)")
        for p in sorted({r['p'] for r in R if r['c']==c}):
            for k in kinds:
                rows=[r for r in R if r['p']==p and r['kind']==k and r['c']==c]
                if rows: print(f"  p={p:4d} {k:7s}"," ".join(f"{med([r['rc'] for r in rows if r['x']==x]):.3f}" if any(r['x']==x for r in rows) else "  -  " for x in xs))
        sub=[r for r in R if r['c']==c and 'cos' in r]
        print(" lmin<0:",sum(r['lmin']<0 for r in R if r['c']==c),"/",sum(r['c']==c for r in R),
              " period-2 frac:",np.mean([r['cos']<-0.99 for r in sub]).round(3)," fixed frac:",np.mean([r['fixed'] for r in sub]).round(3),
              " median eta_c*kappa(s_lock)/2:",med([r['klock'] for r in sub]).round(4)," median kappa(s_lock)/S:",med([r['kd'] for r in sub]).round(3))
        neg=[r for r in sub if r['lmin']<0]
        if neg: print(" when lmin<0: period-2 frac",np.mean([r['cos']<-0.99 for r in neg]).round(3)," median r_c",med([r['rc'] for r in neg]).round(3))
        g=np.array([1-r['spike_share'] for r in sub]); y=np.array([r['rc']-1 for r in sub]); ok=np.isfinite(y)
        print(" corr(r_c-1, glassy share):",np.corrcoef(g[ok],y[ok])[0,1].round(3))
        for lo,hi in ((.2,.4),(.4,.6),(.6,.8),(.8,1.01)):
            m=(g>=lo)&(g<hi)&ok; print(f"   glassy {lo}-{hi}: n={m.sum():3d} median r_c-1={np.median(y[m]) if m.any() else np.nan:.3f}")
    ex=[r for r in R if r['exact']]
    print("\nexact-S runs (p<=24): r_c<1 count",sum(r['rc']<1 for r in ex),"/",len(ex))
