"""Figure 3: the observable trade-off and its mechanism (QM9-9).
usage: python qo2_figures/fig3.py   (reads qo2_results/, writes figs/Figure_Pareto.png)"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import *
from figstyle import apply_figure_style, panel_letter, set_frame, render_check
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator
C = OUT
apply_figure_style(sizes=(8,7,6.5))
PP=pd.read_csv(OUT+'/pareto_t9.csv'); S=pd.read_csv(OUT+'/summary_main.csv'); VA=pd.read_csv(C+'/val_agg.csv')
lam=PP[PP.model.str.startswith('lam_')].copy(); lam['lam']=lam.model.str[4:].astype(float); lam=lam.sort_values('lam')
phi=PP[PP.model.str.startswith('phi_')].copy(); phi['phi']=phi.model.str[4:].astype(float)
phi=pd.concat([phi,lam[lam.lam==1].assign(phi=0.1)]).sort_values('phi')
va=VA[VA.model.str.match(r'^g_0\.001_0\.1_')].copy(); va['lam']=va.model.str.split('_').str[-1].astype(float); va=va.sort_values('lam')
s9=S[S.set=='t9'].set_index('model')
fig,axs=plt.subplots(1,4,figsize=(7.2,2.45),gridspec_kw=dict(wspace=0.62))
ax=axs[0]; ax.plot(lam.fock,lam.density,'-',color=MODC['qo2'],lw=1,zorder=1); ax.scatter(lam.fock,lam.density,s=10,color=MODC['qo2'],zorder=2)
for lv,(dx,dy) in {0:(-4,6),1:(5,2),300:(6,-2)}.items():
    r_=lam[lam.lam==lv].iloc[0]; ax.annotate(f'λ={lv:g}',(r_.fock,r_.density),xytext=(dx,dy),textcoords='offset points',fontsize=6.3,color=MODC['qo2'],ha='right' if lv==0 else 'left')
for m in ['two_build','legacy78','omni44','qo2d']:
    ax.scatter(s9.loc[m,'fock'],s9.loc[m,'density'],marker=MODM[m],color=MODC[m],s=22,zorder=3,label=MODL[m])
ax.set_xlabel('Fock MAE (meV)'); ax.set_ylabel('‖D̂ − D‖$_F$'); ax.set_title('Generator weight λ',loc='left'); ax.set_xlim(45,118); ax.set_ylim(0.16,0.37)
ax.legend(frameon=False,fontsize=6,loc='upper right',borderaxespad=0,handletextpad=0.1)
ax=axs[1]; ax.plot(phi.fock,phi.gap,'-',color='#7F3C8D',lw=1); ax.scatter(phi.fock,phi.gap,s=10,color='#7F3C8D',zorder=2)
for pv,(dx,dy) in {0:(5,0),0.1:(5,2),1:(-2,6),3:(-2,6)}.items():
    r_=phi[phi.phi==pv].iloc[0]; ax.annotate(f'φ={pv:g}',(r_.fock,r_.gap),xytext=(dx,dy),textcoords='offset points',fontsize=6.3,color='#7F3C8D',ha='left' if dx>0 else 'center')
for m in ['legacy78','omni44','qo2d']: ax.scatter(s9.loc[m,'fock'],s9.loc[m,'gap_mae'],marker=MODM[m],color=MODC[m],s=22,zorder=3)
ax.set_xlabel('Fock MAE (meV)'); ax.set_ylabel('gap MAE (eV)'); ax.set_title('Frontier weight φ',loc='left'); ax.set_xlim(45,118); ax.set_ylim(0.33,0.97)
ax=axs[2]; ax.plot(lam.lam,lam.core,'-o',ms=3,color=MODC['qo2'],lw=1,label='QM9-9')
ax.plot(va.lam,va.core_share,'--o',ms=3,mfc='white',color='#555',lw=0.8,label='validation')
ax.set_xscale('symlog',linthresh=3e-3); ax.set_xticks([0,0.01,1,100]); ax.set_xticklabels(['0','0.01','1','100'])
ax.xaxis.set_minor_locator(NullLocator())
ax.set_xlabel('λ (Hartree$^{-2}$)'); ax.set_ylabel('core-row share of Fock error²'); ax.set_title('Core rows explain it',loc='left'); ax.legend(frameon=False,fontsize=6.3,loc='upper right',borderaxespad=0)
ax=axs[3]; mods=['two_build','legacy78','omni44','qo2d','qo2']; sets=['t8','t9','q7']
for j,m in enumerate(mods):
    v=S[(S.model==m)].set_index('set').loc[sets,'core']
    ax.scatter(np.arange(3)+(j-2)*0.14,v,marker=MODM[m],color=MODC[m],s=18,edgecolor='k' if m=='qo2' else MODC[m],lw=0.4,label=MODL[m])
ax.set_xticks(range(3)); ax.set_xticklabels(['QM9-8','QM9-9','QM7'],rotation=35,ha='right'); ax.set_ylabel('core-row share'); ax.set_ylim(0.3,0.85)
ax.set_title('Per model',loc='left')
for a_,l in zip(axs,'abcd'): panel_letter(a_,l,dx=-0.42)
fig.savefig(FIG+'/Figure_Pareto.png',dpi=400)
