import json, numpy as np, sys
def med(v):
    v=[a for a in v if a is not None and np.isfinite(a)]; return np.median(v) if v else np.nan
def table(R, groups, label):
    names_h=list(R[0]["heur"]); names_o=list(R[0]["opt"])
    hdr=f"{'':26s}"+"".join(f"{g[0]:>9s}" for g in groups); print(f"\n### {label}\n"+hdr)
    def row(nm,fn): print(f"{nm:26s}"+"".join(f"{med([fn(r) for r in rr]):9.3f}" for _,rr in groups))
    row("glassy share",lambda r:r["glass"]); row("SDP/S_ref",lambda r:r["SDP"]/r["S_ref"])
    for h in names_h: row(h,lambda r,h=h:r["heur"][h])
    print("-- optimizers: q_dir (κ of pattern at divergence / S_ref) | q_thr (edge/(η_c S_ref)) | flip frac")
    for o in names_o:
        print(f"{o:26s}"+"".join(f"{med([r['opt'][o]['q_dir'] for r in rr]):5.2f}|{med([r['opt'][o]['q_thr'] for r in rr]):4.2f}|{med([r['opt'][o]['flip'] for r in rr]):3.1f}"[:9].rjust(9) if False else
              f"  {med([r['opt'][o]['q_dir'] for r in rr]):.2f}/{med([r['opt'][o]['q_thr'] for r in rr]):.2f}/{med([r['opt'][o]['flip'] for r in rr]):.1f}" for _,rr in groups))
R=[json.loads(l) for l in open("results/sweep.jsonl")]
for kind in ("flat","quarter"):
  for p in (100,300,1000):
    g=[(f"x={x:g}",[r for r in R if r["p"]==p and r["kind"]==kind and r["x"]==x]) for x in (0,.75,1.25,2,5)]
    table(R,g,f"spiked SK p={p} {kind}")
T=[json.loads(l) for l in open("results/toy_hess.jsonl")]
g=[(f"{w[:4]} n={n}",[r for r in T if r["n"]==n and r["which"]==w]) for w in ("init","trained") for n in (16,64,256,1024)]
table(T,g,"toy MLP 433 params, Gauss-Newton (cols: init/trained, n data)")
