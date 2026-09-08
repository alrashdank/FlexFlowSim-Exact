"""Regenerate Figures 2, 4 and 7 from the result files. Run from the code/ directory."""
import json, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from tiecheck import solve2
plt.style.use('seaborn-v0_8-whitegrid')
# Figure 2: optimal policy, r=0.2, rho=0.8, N=120, redirecting boundary
r=0.2; lam=0.8*(1+r); N=120
opt,pol,_=solve2(N,lam,1.0,r,tol=1e-10,boundary="redirect")
top=[max([n1 for n1 in range(N+1) if pol[n0,n1]==1],default=-1) for n0 in range(41)]
xs=np.arange(41); ys=np.array(top,float)+1
fig,ax=plt.subplots(figsize=(7.4,4.6),dpi=125)
ax.fill_between(xs,0,ys,step='post',color='#9dc3e6',alpha=.85)
n0=np.linspace(4,40,200); ax.plot(n0,0.2*n0-0.8,color='#a51c30',lw=2.4,label='SED boundary')
n0b=np.linspace(4,16,50); ax.plot(n0b,n0b-4,'--',color='#2e8b57',lw=2.4,label='Threshold (T=4) boundary')
ax.set_xlim(0,40); ax.set_ylim(0,12); ax.set_xlabel('Fast-server queue  n$_0$'); ax.set_ylabel('Slow-server queue  n$_1$'); ax.legend()
fig.tight_layout(); fig.savefig('../figures/fig2_optimal_policy.png')
# Figure 4: variability
rows=sorted(json.load(open('../results/variability_rows.json')),key=lambda r:r['cv'])
fig,ax=plt.subplots(figsize=(7.6,3.9),dpi=125)
ax.plot([r['cv'] for r in rows],[r['sed_gap'] for r in rows],'-o',color='#a51c30',lw=2.2,ms=8)
ax.axvline(1.0,color='#999',ls='--'); ax.set_xlabel('Coefficient of variation of service time'); ax.set_ylabel('SED optimality gap (%)')
fig.tight_layout(); fig.savefig('../figures/fig4_variability.png')
# Figure 7: rate scan
d=sorted(json.load(open('../results/scan_a.json')),key=lambda r:r['a'])
inc=[r for r in d if r['ties']==0]; rnd=[r for r in d if r['ties']>0]
fig,ax=plt.subplots(figsize=(7.6,4.0),dpi=125)
ax.plot([r['a'] for r in inc],[r['sed_fast'] for r in inc],'-o',color='#a51c30',lw=2,ms=5,label='speed-aware index, recomputed at each a')
ax.plot([r['a'] for r in inc],[r['plane'] for r in inc],'-s',color='#1f4e79',lw=2,ms=5,label='switching plane, tuned once at a = 0.5')
for r in rnd:
    ax.plot([r['a'],r['a']],[r['sed_slow'],r['sed_fast']],color='#a51c30',lw=1.2,ls=':')
    ax.plot([r['a']],[r['sed_fast']],'x',color='#a51c30',ms=7); ax.plot([r['a']],[r['sed_slow']],'+',color='#a51c30',ms=8,mew=1.6)
ax.set_xlabel('speed parameter a, servers (1, a, a²)'); ax.set_ylabel('optimality gap (%)'); ax.legend(fontsize=9)
fig.tight_layout(); fig.savefig('../figures/fig7_rate_scan.png'); print("figures written")
