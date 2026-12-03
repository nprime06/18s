import json, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
R=[json.loads(l) for l in open("results/sweep.jsonl")]; T=[json.loads(l) for l in open("results/toy_hess.jsonl")]
fig,ax=plt.subplots(1,2,figsize=(12,4.5))
for kind,c in (("flat","#2a6fdb"),("quarter","#d9822b")):
    for p,mk in ((100,"o"),(300,"s"),(1000,"^")):
        rr=[r for r in R if r["kind"]==kind and r["p"]==p]
        ax[0].scatter([r["glass"] for r in rr],[1-r["opt"]["signGD"]["q_dir"] for r in rr],c=c,marker=mk,s=22,alpha=.8,label=f"SK {kind} p={p}")
ax[0].scatter([r["glass"] for r in T],[1-r["opt"]["signGD"]["q_dir"] for r in T],c="k",marker="x",label="toy MLP GGN")
ax[0].set_xlabel("glassy share of S∞  (1 − λ(uᵀs*)²/S∞)"); ax[0].set_ylabel("signGD cut gap  1 − κ(s_lock)/S∞"); ax[0].legend(fontsize=7)
names=["signGD","signSGD σ=.1","signSGD σ=.3","signSGD σ=1","signSGD σ:.5→0","HB β=.3","HB β=.5","HB β=.9","Signum β=.3","Signum β=.9","Lion .9/.99","Adam .9/.999","Adam 0/.999"]
H=["SPI (1 start)","greedy (1 start)","GW (1 rounding)","SA 200 sweeps (1 run)"]
rr=[r for r in R if r["p"]==1000 and r["x"]==0]
vals=[np.median([r["opt"][n]["q_dir"] for r in rr if r["opt"][n]["q_dir"]]) for n in names]+[np.median([r["heur"][h] for r in rr]) for h in H]
flip=[np.median([r["opt"][n]["flip"] for r in rr if r["opt"][n]["flip"] is not None]) for n in names]+[1]*len(H)
cols=["#2a6fdb" if f>.95 else "#c0392b" for f in flip[:len(names)]]+["#7f8c8d"]*len(H)
ax[1].barh(range(len(vals)),vals,color=cols); ax[1].set_yticks(range(len(vals))); ax[1].set_yticklabels(names+H,fontsize=8); ax[1].invert_yaxis()
ax[1].set_xlim(.3,1.01); ax[1].set_xlabel("κ(found s)/S_ref   (pure SK, p=1000, median of 6)")
ax[1].set_title("blue: period-2 lock-in · red: other instability · grey: classic heuristic",fontsize=8)
plt.tight_layout(); plt.savefig("results/maxcut_quality.png",dpi=130)
