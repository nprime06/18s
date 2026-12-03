"""Summarize analysis.jsonl: does Hessian glassiness predict the sign-GD gap?"""
import json,numpy as np,collections
from scipy.stats import spearmanr,pearsonr
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
A=[json.loads(l) for l in open("analysis.jsonl")]
SKa,SKb=0.2372,-0.0483        # spiked-SK fit (p>=400): r_c-1 = a*G + b, G = 1 - spike share
PRED=["G_spec_k1","G_spec_k3","G_spec_k10","G_spec_kout","G_round_k1","G_round_kout","sdp_gap",
      "E_med_gap","E_min_gap","q_top10","q_mean","n_uniq_frac","p_hit_best","Sinf_over_plam1","sum_abs_diag_frac","negmass"]
out=[]
def P(*a): s=" ".join(str(x) for x in a); print(s); out.append(s)
# ---- 1. in-training gap at sign-GD EoS ----
runs=collections.defaultdict(dict)
for d in A: runs[d["tag"]][d["ckpt"]]=d
E=[]
for tag,c in runs.items():
    if c["last"]["opt"]!="linf": continue
    L=[c["last"],c["last2"]]; eta=L[0]["eta"]
    K=np.mean([d["kappa_g"] for d in L]); S=np.mean([d["Sinf"] for d in L])
    if eta*K/2<0.9: continue          # not at EoS
    row=dict(tag=tag,arch=L[0]["arch"],f=L[0]["f"],p=L[0]["p"],lockK=eta*K/2,gap=S/K-1,etaS=eta*S/2,
             etaShi=eta*np.mean([d.get("S_hi",np.nan) for d in L])/2)
    for k in PRED+["q_g"]: row[k]=np.mean([d[k] for d in L])
    row["P_rc"]=np.mean([d["P_rc"] for d in L])
    E.append(row)
P(f"## In-training sign-GD EoS (n={len(E)} runs with eta*kappa(sign g)/2 > 0.9; averaged over the 2 cycle points)")
P("eta*kappa(sign g)/2: median %.3f, range %.3f-%.3f"%(np.median([e['lockK'] for e in E]),min(e['lockK'] for e in E),max(e['lockK'] for e in E)))
g=np.array([e["gap"] for e in E])
P("gap = S_inf/kappa(sign g) - 1: median %.3f, IQR %.3f-%.3f, range %.3f-%.3f"%(np.median(g),*np.percentile(g,[25,75]),g.min(),g.max()))
P("eta*S_hi/2 (SDP upper bound): median %.3f"%np.nanmedian([e['etaShi'] for e in E]))
P("\n| predictor | Pearson r | Spearman rho |\n|---|---|---|")
for k in PRED+["q_g","P_rc"]:
    x=np.array([e[k] for e in E]); 
    if np.std(x)==0: continue
    P(f"| {k} | {pearsonr(x,g)[0]:.2f} | {spearmanr(x,g)[0]:.2f} |")
G=np.array([e["G_spec_k1"] for e in E]); pred=SKa*G+SKb
P("\nSK-calibrated prediction gap = %.3f*G_spec_k1 %.3f: MAE %.3f, median signed error (obs-pred) %.3f, median pred %.3f"%(SKa,SKb,np.mean(abs(g-pred)),np.median(g-pred),np.median(pred)))
P("\n| arch | n | median gap | median G_spec_k1 | median G_round_kout | median sdp_gap |\n|---|---|---|---|---|---|")
by=collections.defaultdict(list)
for e in E: by[e["arch"]].append(e)
for a,es in sorted(by.items()):
    P(f"| {a} | {len(es)} | {np.median([e['gap'] for e in es]):.3f} | {np.median([e['G_spec_k1'] for e in es]):.2f} | {np.median([e['G_round_kout'] for e in es]):.3f} | {np.median([e['sdp_gap'] for e in es]):.3f} |")
P("\n| step size f | n | median gap |\n|---|---|---|")
for f in (0.5,0.7,0.9):
    es=[e for e in E if e["f"]==f]; P(f"| {f} | {len(es)} | {np.median([e['gap'] for e in es]):.3f} |")
# ---- 2. frozen quadratic on H_+ at every checkpoint ----
F=[d for d in A if np.isfinite(d.get("P_rc",np.nan))]
x=np.array([d["P_G_spec_k1"] for d in F]); y=np.array([d["P_rc"]-1 for d in F])
yl=np.array([d["P_Sinf"]/d["P_kappa_lock"]-1 for d in F])
P(f"\n## Frozen-quadratic sign descent on H_+ (all {len(F)} checkpoints)")
P("r_c-1 vs G_spec_k1(H_+): Pearson %.2f, Spearman %.2f; SK-line MAE %.3f; median r_c-1 %.3f"%(pearsonr(x,y)[0],spearmanr(x,y)[0],np.mean(abs(y-(SKa*x+SKb))),np.median(y)))
P("r_c-1 vs S_inf/kappa(diverging sign pattern)-1: Pearson %.2f, median abs diff %.3f"%(pearsonr(y,yl)[0],np.median(abs(y-yl))))
for k in ("P_G_round_kout","P_sdp_gap","P_E_med_gap","P_q_top10","P_n_uniq_frac","P_G_spec_kout"):
    z=np.array([d[k] for d in F if k in d]) 
    if len(z)==len(y): P(f"  r_c-1 vs {k}: Pearson {pearsonr(z,y)[0]:.2f}, Spearman {spearmanr(z,y)[0]:.2f}")
P("\n| checkpoint | n | median G_spec_k1 | median G_round_kout | median sdp_gap | median frozen r_c-1 |\n|---|---|---|---|---|---|")
for ck in ("init","mid0.25","onset","mid0.5","mid0.75","last"):
    ds=[d for d in F if d["ckpt"]==ck]
    if ds: P(f"| {ck} | {len(ds)} | {np.median([d['G_spec_k1'] for d in ds]):.2f} | {np.median([d['G_round_kout'] for d in ds]):.3f} | {np.median([d.get('sdp_gap',np.nan) for d in ds]):.3f} | {np.median([d['P_rc']-1 for d in ds]):.3f} |")
for opt in ("linf","gd"):
    ds=[d for d in F if d["opt"]==opt]
    P(f"  {opt}: n={len(ds)} median frozen r_c-1 {np.median([d['P_rc']-1 for d in ds]):.3f}")
open("summary.md","w").write("\n".join(out)+"\n")
# ---- figure ----
SK=[json.loads(l) for l in open("sk_results.jsonl")]; SK=[d for d in SK if d["p"]>=400 and d["rc"]==d["rc"]]
fig,ax=plt.subplots(1,2,figsize=(10,4),sharey=True)
for a in ax: a.scatter([1-d["spike_share"] for d in SK],[d["rc"]-1 for d in SK],s=6,c="0.75",label="spiked SK (frozen)")
xx=np.linspace(0,1,10)
for a in ax: a.plot(xx,SKa*xx+SKb,"k--",lw=1,label="SK fit")
ax[0].scatter(G,g,s=16,c="C3",label="nets: S∞/κ(sign g)−1 at sign-GD EoS"); ax[0].set_title("in-training gap")
ax[1].scatter(x,y,s=10,c=["C0" if d["opt"]=="gd" else "C3" for d in F],label="nets: frozen H₊ r_c−1"); ax[1].set_title("frozen quadratic on H₊ (blue GD, red sign-GD ckpts)")
for a in ax: a.set_xlabel("glassy share G = 1 − λ₁(v₁·s*)²/S∞"); a.legend(fontsize=7)
ax[0].set_ylabel("gap")
plt.tight_layout(); plt.savefig("gap_vs_glassy.png",dpi=130)
json.dump(E,open("eos_runs.json","w"),default=float)
