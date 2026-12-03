"""Check S_inf lower bound: 200 vs 3000 restarts on 8 EoS checkpoints."""
import os; os.environ["OMP_NUM_THREADS"]="1"
import json,numpy as np,torch,lib,train
from multiprocessing import Pool
E=json.load(open("eos_runs.json")); A={(d["tag"],d["ckpt"]):d for d in map(json.loads,open("analysis.jsonl"))}
def job(tag):
    d=A[(tag,"last")]; Z=np.load(f"runs/{tag}.npz"); P=train.build(d["arch"],d["seed"])
    H=P.hess(torch.tensor(Z[str(d["t"])])); rng=np.random.default_rng(7)
    S,V=lib.local_opts(H,3000,rng); return tag,d["Sinf"],V.max(),d.get("S_hi")
tags=[e["tag"] for e in E][::6]
with Pool(4) as p:
    for tag,s200,s3k,shi in p.imap_unordered(job,tags): print(f"{tag:40s} S200={s200:.4g} S3000={s3k:.4g} rel_gain={s3k/s200-1:+.4f} S_hi/S3000={shi/s3k:.3f}",flush=True)
