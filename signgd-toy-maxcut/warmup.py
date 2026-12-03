"""Direction: is the locked gap a property of H or of the path? Vary only the eta-warmup length."""
import os,sys,json
os.environ["OMP_NUM_THREADS"]="1"
import run_all as R
def j(a):
    w,nm,sd,r=a; R.WARM=w; d=R.job((nm,sd,r)); d['warm']=w; return d
if __name__=="__main__":
    from multiprocessing import Pool
    jobs=[(w,nm,sd,r) for nm in ('dig_cnn_c4','dig_mlp_h8','dig_pca16_h16','mlp_tanh_d4h4','mlp_tanh_d20h30') for sd in (0,1) for r in (1.4,2.0) for w in (0.1,0.25,0.6,0.8)]
    with Pool(3) as p, open('results/warmup.jsonl','w') as f:
        for d in p.imap_unordered(j,jobs): f.write(json.dumps(d)+"\n"); f.flush()
