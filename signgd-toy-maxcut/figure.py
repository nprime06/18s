import json,numpy as np,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
R=[json.loads(l) for f in ('results/runs.jsonl','results/runs_large.jsonl') for l in open(f)]
E=[r for r in R if r['ok'] and 0.85<=r['eta_klock']<=1.15 and r['osc_rel']>1e-6 and r['L']>1e-10]
C=['#257de0','#f47230','#00b894']; lab=['n ≤ 24 (exact S∞)','n = 200–660','n = 1.6k–2.4k']
fig,ax=plt.subplots(1,3,figsize=(13,3.8))
for t in range(3):
    S=[r for r in E if r['tier']==t]
    ax[0].scatter([r['n_lam_gt10'] for r in S],[r['gap_lock'] for r in S],s=22,c=C[t],edgecolors='white',linewidths=1,label=lab[t])
    ax[1].scatter([r['rc_static']-1 if r.get('rc_static') else np.nan for r in S],[r['gap_lock'] for r in S],s=22,c=C[t],edgecolors='white',linewidths=1)
ax[0].set_xscale('log'); ax[0].set_xlabel('# Hessian eigenvalues > 0.1·λ₁'); ax[0].set_ylabel('gap = 1 − κ(s_lock)/S∞'); ax[0].legend(frameon=False,fontsize=8)
ax[0].set_title('Gap vs Hessian outlier count (ρ=.42)',fontsize=10)
ax[1].plot([0,.3],[0,.3],color='#999',lw=1); ax[1].set_xlim(-.005,.1); ax[1].set_xlabel('static gap r_c − 1 (frozen-H sign descent)'); ax[1].set_title('Dynamical vs static gap (ρ=.14)',fontsize=10)
T=[json.loads(l) for l in open('results/traj.jsonl')]
for i,(nm,r) in enumerate([('dig_mlp_h8',1.4),('dig_cnn_c4',1.4),('mlp_tanh_d20h30',2.0)]):
    d=next(x for x in T if x['model']==nm and x['r']==r)
    ax[2].plot([q['t'] for q in d['rows']],[q['gap'] for q in d['rows']],color=C[i],lw=2,label=nm)
ax[2].axvline(2000,color='#999',lw=1,ls='--'); ax[2].text(2080,.19,'η warmup ends',fontsize=8,color='#666')
ax[2].set_xlabel('step'); ax[2].set_title('Gap freezes when η stops rising',fontsize=10); ax[2].legend(frameon=False,fontsize=8)
for a in ax:
    a.spines[['top','right']].set_visible(False); a.grid(alpha=.25,lw=.5)
plt.tight_layout(); plt.savefig('results/signgd_maxcut_gap.png',dpi=150)
