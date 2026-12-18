"""Figure 6: SCF initial-guess experiment (PySCF, 1,000 test molecules).
usage: python qo2_figures/fig6.py   (reads qo2_results/, writes figs/Figure_SCF.png)"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import *
from figstyle import apply_figure_style, panel_letter, set_frame, render_check
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
C = OUT
apply_figure_style(sizes=(8,7,6.5))
F=pd.read_csv(C+'/scf_results.csv'); F['builds']=F.cycles+1+F.extra_builds
GL={'1e':'core Hamiltonian','huckel':'extended Hückel','atom':'SAD (atom)','minao':'MINAO (default)','twobuild':'restart from B','legacy78':'Legacy-78','omni44':'Omni-44','qo2d':'QO2-D','qo2':'QO2'}
GC={'1e':'#BBBBBB','huckel':'#BBBBBB','atom':'#8C8C8C','minao':'#555555','twobuild':'#9A9A9A','legacy78':MODC['legacy78'],'omni44':MODC['omni44'],'qo2d':MODC['qo2d'],'qo2':MODC['qo2']}
order=['1e','huckel','atom','minao','twobuild','legacy78','omni44','qo2d','qo2']
agg=F.groupby('guess').agg(cyc=('cycles','mean'),extra=('extra_builds','mean'),conv=('converged','mean')).loc[order]
fig=plt.figure(figsize=(7.2,4.9)); gs=fig.add_gridspec(2,2,hspace=0.55,wspace=0.55,left=0.17)
ax=fig.add_subplot(gs[0,0]); y=np.arange(len(order))
ax.barh(y,agg.cyc+1,color=[GC[g] for g in order],edgecolor='none',height=0.7,label='SCF builds')
ax.barh(y,agg.extra,left=agg.cyc+1,color='white',edgecolor=[GC[g] for g in order],hatch='////',height=0.7,lw=0.6,label='input builds A, B')
ax.axvline(agg.loc['minao','cyc']+1,color='k',lw=0.6,ls=':')
for yi,g in zip(y,order):
    tot=agg.loc[g,'cyc']+1+agg.loc[g,'extra']; s=f'{tot:.2f}'+('' if agg.loc[g,'conv']==1 else f' ({100*(1-agg.loc[g,"conv"]):.1f}% unconv.)')
    ax.text(tot+0.3,yi,s,va='center',fontsize=6.5)
ax.set_yticks(y); ax.set_yticklabels([GL[g] for g in order]); ax.set_xlabel('mean Fock builds to convergence'); ax.set_xlim(0,33)
ax.set_title('No net saving in builds',loc='left'); ax.legend(frameon=False,fontsize=6.5,loc='upper right',borderaxespad=0)
ax=fig.add_subplot(gs[0,1]); idem=['1e','huckel','twobuild','legacy78','omni44','qo2d','qo2']
data=[F[F.guess==g].E_guess_err.values*1000 for g in idem]
bp=ax.boxplot(data,orientation='horizontal',whis=(5,95),showfliers=False,patch_artist=True,widths=0.6,medianprops=dict(color='k',lw=1))
for b,g in zip(bp['boxes'],idem): b.set_facecolor(GC[g]); b.set_edgecolor('k'); b.set_linewidth(0.5)
ax.set_xscale('log'); ax.set_yticks(range(1,len(idem)+1)); ax.set_yticklabels([GL[g] for g in idem]); ax.set_xlabel('E[guess] − E$_{RHF}$ (mEh)')
ax.set_title('QO2: lowest guess energy',loc='left')
ax=fig.add_subplot(gs[1,0]); d=F[F.guess=='qo2']; rng=np.random.default_rng(1)
ax.scatter(d.E_guess_err*1000,d.cycles+rng.uniform(-0.2,0.2,len(d)),s=4,color=MODC['qo2'],alpha=0.4,lw=0)
rho=spearmanr(d.E_guess_err,d.cycles)[0]; ax.set_xscale('log'); ax.set_xlabel('QO2 guess energy error (mEh)'); ax.set_ylabel('SCF cycles after guess')
ax.text(0.03,0.95,f'Spearman ρ = {rho:.2f}',transform=ax.transAxes,fontsize=6.5,va='top'); ax.set_title('Better guess, fewer cycles',loc='left'); ax.margins(0.04)
ax=fig.add_subplot(gs[1,1]); P=F.pivot_table(index=['set','id'],columns='guess',values='builds')
for k,(b,col) in enumerate([('minao','#555555'),('twobuild','#9A9A9A')]):
    dd=(P['qo2']-P[b]).value_counts().sort_index()
    ax.bar(dd.index+(k-0.5)*0.38,dd.values/len(P)*100,width=0.38,color=col,label=f'QO2 − {GL[b]}')
ax.axvline(0,color='k',lw=0.5); ax.set_xlabel('difference in total Fock builds'); ax.set_ylabel('molecules (%)'); ax.set_title('Mostly equal; more vs MINAO',loc='left')
ax.legend(frameon=False,fontsize=6.5,loc='upper left',borderaxespad=0); ax.set_xticks(range(-3,4)); ax.set_ylim(0,85)
for a_,l in zip(fig.axes,'abcd'): panel_letter(a_,l,dx=-0.5 if l in 'ab' else -0.25)
fig.savefig(FIG+'/Figure_SCF.png',dpi=400)
