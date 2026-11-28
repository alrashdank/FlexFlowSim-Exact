"""Regenerate every figure in the paper with one shared style, at 300 dpi.
File names keep the numbering of the first submission. In the revised manuscript
fig1, fig2, fig3 and fig5 keep their numbers, fig7 is Figure 4, fig4 is Figure 6 and
fig6 is Figure A.1.
fig1, fig3, fig5 and fig6 are drawn from the values reported in Tables 2, 3 and 4 and
the interaction map; fig2, fig4 and fig7 from the solver output in ../results.
Run from inside code/."""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import rcParams
from matplotlib.colors import LinearSegmentedColormap
HERE=os.path.dirname(os.path.abspath(__file__)); RES=os.path.join(HERE,"..","results"); FIG=os.path.join(HERE,"..","figures")
rcParams.update({"font.family":"serif","font.serif":["DejaVu Serif","Times New Roman"],
 "mathtext.fontset":"dejavuserif","font.size":10.5,"axes.labelsize":11,"legend.fontsize":9.5,
 "xtick.labelsize":10,"ytick.labelsize":10,"axes.linewidth":0.7,"axes.edgecolor":"#444444",
 "axes.grid":True,"grid.color":"#d9d9d9","grid.linewidth":0.5,"xtick.direction":"out",
 "ytick.direction":"out","xtick.major.width":0.7,"ytick.major.width":0.7,"xtick.major.size":3.5,
 "ytick.major.size":3.5,"legend.frameon":False,"figure.dpi":300,"savefig.dpi":300,
 "savefig.bbox":"tight","savefig.pad_inches":0.03})
W,H=6.5,3.6
RED,BLUE,GREEN,GREY="#a11c2e","#1f4e79","#2e7d5b","#8a8a8a"
HEAT=LinearSegmentedColormap.from_list("heat",["#fdf6e3","#f6d78a","#e8913c","#c0392b","#7b1523"])
def finish(fig,ax,name):
    for s in ("top","right"): ax.spines[s].set_visible(False)
    ax.set_axisbelow(True); fig.savefig(os.path.join(FIG,name)); plt.close(fig); print("  wrote",name)
def heatmap(vals,rows,cols,xlabel,ylabel,cbar,name):
    a=np.array(vals,float); fig,ax=plt.subplots(figsize=(W,H))
    im=ax.imshow(a,cmap=HEAT,aspect="auto",vmin=0,vmax=a.max())
    ax.set_xticks(range(len(cols)),[str(c) for c in cols]); ax.set_yticks(range(len(rows)),[str(r) for r in rows])
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel); ax.grid(False)
    for i in range(a.shape[0]):
        for j in range(a.shape[1]):
            ax.text(j,i,f"{a[i,j]:.1f}",ha="center",va="center",fontsize=9.5,
                    color="white" if a[i,j]>a.max()*0.62 else "#222222")
    cb=fig.colorbar(im,ax=ax,fraction=0.045,pad=0.02); cb.set_label(cbar,fontsize=10)
    cb.outline.set_linewidth(0.5); cb.ax.tick_params(labelsize=9,width=0.6)
    fig.savefig(os.path.join(FIG,name)); plt.close(fig); print("  wrote",name)
def fig1():
    r=[1.0,0.8,0.6,0.4,0.3,0.2]; sq=[0.00,0.02,0.89,5.61,11.45,25.09]
    sed=[0.00,0.10,0.86,3.31,4.80,10.68]; thr=[0.00,0.02,0.89,2.93,4.74,7.16]
    x=np.arange(len(r)); fig,ax=plt.subplots(figsize=(W,H))
    ax.plot(x,sq,"--o",color=GREY,lw=1.6,ms=5,label="Shortest queue (speed-blind)")
    ax.plot(x,sed,"-o",color=BLUE,lw=1.8,ms=5,label="Shortest expected delay")
    ax.plot(x,thr,"-s",color=GREEN,lw=1.8,ms=5,label="Tuned routing threshold")
    ax.set_xticks(x); ax.set_xticklabels([f"{v:g}" for v in r])
    ax.set_xlabel("Speed ratio $r$  (axis reversed: $r$ decreases, heterogeneity increases, to the right)"); ax.set_ylabel("Optimality gap (%)")
    ax.set_ylim(-0.8,27); ax.legend(loc="upper left"); finish(fig,ax,"fig1_gap_vs_heterogeneity.png")
def fig3():
    heatmap([[0.0,0.0,0.3,2.3,5.7],[0.0,0.1,0.8,3.4,10.6],[0.0,0.1,0.9,3.3,10.7],
             [0.0,0.1,0.7,2.4,7.9],[0.1,0.1,0.5,1.5,4.9]],
            ["0.50","0.70","0.80","0.90","0.95"],["1.0","0.8","0.6","0.4","0.2"],
            "Speed ratio $r$   (smaller = more heterogeneous)",r"Load $\rho$",
            "SED optimality gap (%)","fig3_load_heterogeneity.png")
def fig5():
    labels=["Linear\n$E[N]$","Convex\n$E[N^2]$","Tail\n$P(N>8)$"]
    sed,thr,two=[10.7,16.7,19.6],[7.2,9.9,10.8],[0.0,0.1,0.1]
    x=np.arange(3); w=0.26; fig,ax=plt.subplots(figsize=(W,H))
    for off,v,c,lab in ((-w,sed,BLUE,"SED index"),(0,thr,GREEN,"One-parameter threshold"),
                        (w,two,"#d99b1c","Two-parameter switching curve")):
        b=ax.bar(x+off,v,w*0.92,color=c,edgecolor="none",label=lab); ax.bar_label(b,fmt="%.1f",fontsize=9,padding=2)
    ax.set_xticks(x,labels); ax.set_ylabel("Optimality gap (%)"); ax.set_ylim(0,23)
    ax.legend(loc="upper left"); ax.xaxis.grid(False); finish(fig,ax,"fig5_objectives.png")
def fig6():
    heatmap([[0.0,0.2,1.5,5.6,8.3,19.6],[0.0,0.2,1.3,4.9,7.3,16.7],[0.0,0.1,0.9,3.3,4.8,10.7]],
            ["Tail\n$P(N>8)$","Convex\n$E[N^2]$","Linear\n$E[N]$"],["1","0.8","0.6","0.4","0.3","0.2"],
            "Speed ratio $r$   (1 = identical servers, 0.2 = strong heterogeneity)","",
            "SED optimality gap (%)","fig6_interaction.png")
def fig2():
    from tiecheck import solve2
    r=0.2; lam=0.8*(1+r); N=120
    pol=solve2(N,lam,1.0,r,tol=1e-10,boundary="redirect")[1]
    top=[max([n1 for n1 in range(N+1) if pol[n0,n1]==1],default=-1) for n0 in range(41)]
    xs=np.arange(41); ys=np.array(top,float)+1
    fig,ax=plt.subplots(figsize=(W,H))
    ax.fill_between(xs,0,ys,step="post",color="#c7dcef",edgecolor="#7ba7cc",linewidth=0.6)
    n0=np.linspace(4,40,200); ax.plot(n0,0.2*n0-0.8,color=RED,lw=1.8,label="SED boundary")
    ax.plot(np.linspace(4,16,50),np.linspace(4,16,50)-4,"--",color=GREEN,lw=1.8,label="Threshold ($T=4$) boundary")
    ax.set_xlim(0,40); ax.set_ylim(0,12)
    ax.set_xlabel("Fast-server queue  $n_0$"); ax.set_ylabel("Slow-server queue  $n_1$")
    ax.text(23,8.6,"route to fast",fontsize=10,color="#555555")
    ax.text(27,3.1,"optimal:\nroute to slow",fontsize=10,color="#1f4e79")
    ax.legend(loc="upper right"); finish(fig,ax,"fig2_optimal_policy.png")   # upper right: clear of the threshold line
def fig4():
    rows=sorted(json.load(open(os.path.join(RES,"variability_rows.json"))),key=lambda z:z["cv"])
    cv=[z["cv"] for z in rows]; g=[z["sed_gap"] for z in rows]
    fig,ax=plt.subplots(figsize=(W,H))
    ax.plot(cv,g,"-o",color=RED,lw=1.8,ms=5.5); ax.axvline(1.0,color="#aaaaaa",lw=0.8,ls="--")
    for c,v in zip(cv,g): ax.annotate(f"{v:.1f}%",(c,v),textcoords="offset points",xytext=(6,6),fontsize=9)
    ax.text(1.03,19.4,"exponential",fontsize=9.5,color="#666666",va="top")
    ax.text(0.62,9.6,"Erlang-$k$",fontsize=10,color="#666666",ha="center")
    ax.text(1.95,11.2,"hyperexponential",fontsize=10,color="#666666",ha="center")
    ax.set_xlim(0.35,2.65); ax.set_ylim(0,21)
    ax.set_xticks([0.5,0.75,1.0,1.25,1.5,1.75,2.0,2.25,2.5])
    ax.set_xlabel("Coefficient of variation of service time"); ax.set_ylabel("SED optimality gap (%)")
    finish(fig,ax,"fig4_variability.png")
def fig7():
    d=sorted(json.load(open(os.path.join(RES,"scan_a.json"))),key=lambda z:z["a"])
    inc=[z for z in d if z["ties"]==0]; tied=[z for z in d if z["ties"]>0]
    fig,ax=plt.subplots(figsize=(W,H))
    ax.plot([z["a"] for z in inc],[z["sed_fast"] for z in inc],"-o",color=RED,lw=1.7,ms=4.5,
            label="speed-aware index, recomputed at each $a$")
    ax.plot([z["a"] for z in inc],[z["plane"] for z in inc],"-s",color=BLUE,lw=1.7,ms=4.5,
            label="switching plane, tuned once at $a=0.5$")
    for k,z in enumerate(tied):
        ax.plot([z["a"],z["a"]],[z["sed_slow"],z["sed_fast"]],":",color=RED,lw=1.0,zorder=1)
        ax.plot([z["a"]],[z["sed_fast"]],"x",color=RED,ms=6.5,mew=1.4,label="commensurate $a$, ties to faster" if k==0 else None)
        ax.plot([z["a"]],[z["sed_slow"]],"+",color=RED,ms=7.5,mew=1.4,label="commensurate $a$, ties to slower" if k==0 else None)
    ax.set_xlabel("Speed parameter $a$, servers $(1, a, a^2)$"); ax.set_ylabel("Optimality gap (%)")
    ax.set_ylim(0,13.5)
    ax.legend(loc="upper center",bbox_to_anchor=(0.5,-0.2),ncol=2,columnspacing=1.4,handletextpad=0.5)   # below the axes: clear of the data
    finish(fig,ax,"fig7_rate_scan.png")
if __name__=="__main__":
    print("regenerating all figures at 300 dpi")
    for f in (fig1,fig2,fig3,fig4,fig5,fig6,fig7): f()
