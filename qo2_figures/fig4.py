"""Figure 4: test accuracy.
usage: python qo2_figures/fig4.py   (reads qo2_results/, writes figs/Figure4_accuracy.png)"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import *
from figstyle import apply_figure_style, panel_letter, set_frame, render_check
import matplotlib.pyplot as plt
C = OUT
apply_figure_style(sizes=(8,7,6.5))
R=pd.read_csv(C+'/test_metrics.csv.gz'); A=pd.read_csv(OUT+'/fig4_means_ci.csv')
mods=['two_build','legacy78','omni44','qo2d','qo2']; sets=['t8','t9','q7']; labs={'t8':'QM9-8','t9':'QM9-9','q7':'QM7'}
fig=plt.figure(figsize=(7.2,2.7)); gs=fig.add_gridspec(1,4,width_ratios=[1.05,1,1,1],wspace=0.55,top=0.8)
ax=fig.add_subplot(gs[0]); d9=R[R.set=='t9']
for m,al in [('legacy78',0.35),('qo2',0.5)]:
    d=d9[d9.model==m]; ax.scatter(d.ref_gap,d.gap,s=4,color=MODC[m],alpha=al,lw=0,marker=MODM[m],label=MODL[m])
lim=[6.5,25.5]; ax.plot(lim,lim,'k--',lw=0.7); ax.set_xlim(lim); ax.set_ylim(lim)
ax.set_xlabel('converged gap (eV)'); ax.set_ylabel('predicted gap (eV)'); ax.set_title('QM9-9 gap',loc='left')
ax.legend(frameon=False,fontsize=6.5,loc='upper left',markerscale=2.5,handletextpad=0.2,borderaxespad=0)
hs=[]
for k,(met,yl,tt,ylim) in enumerate([('gap','gap MAE (eV)','Gap error',(0,1.15)),('density','‖D̂ − D‖$_F$','Density error',(0.12,0.37)),('fock','Fock MAE (meV)','Operator error',(40,125))]):
    ax=fig.add_subplot(gs[k+1])
    for j,m in enumerate(mods):
        if met=='gap' and m=='two_build': continue
        a=A[(A.metric==met)&(A.model==m)].set_index('set').loc[sets]
        x=np.arange(3)+(j-2)*0.15
        h=ax.errorbar(x,a['mean'],yerr=[a['mean']-a.lo,a.hi-a['mean']],fmt=MODM[m],color=MODC[m],ms=4,lw=0.8,capsize=0,label=MODL[m],mec='k' if m=='qo2' else MODC[m],mew=0.4)
        if k==2: hs.append(h)
    ax.set_xticks(range(3)); ax.set_xticklabels([labs[s] for s in sets],rotation=35,ha='right'); ax.set_ylabel(yl); ax.set_title(tt,loc='left'); ax.margins(x=0.12); ax.set_ylim(*ylim)
fig.legend(hs,[MODL[m] for m in mods],loc='upper center',bbox_to_anchor=(0.64,1.0),ncol=5,frameon=False,fontsize=6.8,handletextpad=0.2,columnspacing=1.0)
for a_,l in zip(fig.axes,'abcd'): panel_letter(a_,l,dx=-0.38)
fig.savefig(FIG+'/Figure4_accuracy.png',dpi=400)
