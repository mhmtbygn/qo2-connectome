"""Manuscript Figure 8: learning curves and ablations.
usage: python qo2_figures/fig7.py   (reads qo2_results/, writes figs/Figure7_learning_ablation.png)"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import *
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.ticker import NullFormatter, NullLocator
plt.rcParams.update({'font.size':7,'axes.titlesize':8})
def panel_letter(ax,l,dx,dy): ax.text(dx,dy,l,transform=ax.transAxes,fontweight='bold')
LCA=pd.read_csv(OUT+'/learning_curve.csv'); AB=pd.read_csv(OUT+'/ablation.csv'); S=pd.read_csv(OUT+'/summary_main.csv')
ABL={'abl_p26':'inherited 26 terms only','abl_noreturn':'− return partitions','abl_nodens':'− density-coupled terms','abl_nodist':'− distance split','abl_noelem':'− element channels',
     'abl_lam0':'λ = 0','abl_lam300':'λ = 300','abl_phi0':'φ = 0','abl_phi03':'φ = 0.3','abl_spectral_only':'spectral only (K = 0)',
     'abl_transport_only':'rotation only (H = diag e)','abl_v1data':'600 v1 molecules','abl_v1recipe_dev':'v1 recipe, new data'}
# Shows: Learning curves and ablation: (a-c) test error of QO2 vs number of training molecules (150-3,921) for QM9-8, QM9-9 and QM7, flat beyond 150 molecules; (d) % change of gap, density and Fock error per ablation and test set relative to QO2; inherited 26 terms only raise the density error by 25-26%, lambda = 0 raises the Fock error by 68-70%.
# Changed: Legacy-78 label in panel c placed below its line.
# Methods:
# 1. QO2 hyperparameters (rho = 1e-3, phi = 0.1, lambda = 1) refitted on random subsets of the development molecules (150-2,400; three subsets each) and on all 3,921.
# 2. Panels a-c: mean over the three subsets with standard deviation as error bar; horizontal lines are the predecessor models on QM9-9.
# 3. Panel d: each ablation removes dictionary columns or changes one loss setting, refitted on all development molecules; cells give the change in mean test error relative to QO2 in %, colour clipped at +/-80%.
fig=plt.figure(figsize=(7.2,5.5)); gs=fig.add_gridspec(2,3,height_ratios=[1,1.75],hspace=0.45,wspace=0.42,top=0.95,left=0.22,right=0.93)
pred=S[S.set=='t9'].set_index('model')
for k,(met,yl,tt,col_pred,ylim) in enumerate([('gap','gap MAE (eV)','Gap: flat after 150','gap_mae',(0.33,0.97)),('density','‖D̂ − D‖$_F$','Density: flat','density',(0.16,0.25)),('fock','Fock MAE (meV)','Fock: flat','fock',(45,108))]):
    ax=fig.add_subplot(gs[0,k])
    for s in ['t8','t9','q7']:
        d=LCA[LCA.set==s]
        ax.errorbar(d.ntrain,d[met],yerr=d[met+'_sd'].fillna(0),color=SETC[s],marker='o',ms=3,lw=1,capsize=0,label=SETL[s])
    for m,ls in [('legacy78','--'),('omni44',':')]:
        y=pred.loc[m,col_pred]; ax.axhline(y,color=MODC[m],ls=ls,lw=0.9)
        below=(met=='fock' and m=='legacy78')
        ax.text(130,y-(ylim[1]-ylim[0])*0.025 if below else y+(ylim[1]-ylim[0])*0.025,MODL[m]+' (QM9-9)',color=MODC[m],fontsize=6.5,va='top' if below else 'bottom',ha='left')
    ax.set_xscale('log'); ax.xaxis.set_minor_locator(NullLocator()); ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xticks([150,600,2400]); ax.set_xticklabels(['150','600','2.4k']); ax.set_xlabel('training molecules'); ax.set_ylabel(yl); ax.set_title(tt,loc='left')
    ax.set_xlim(120,4500); ax.set_ylim(*ylim)
    if k==0: ax.legend(frameon=False,fontsize=6.5,loc='center right',borderaxespad=0,handlelength=1.2)
ax=fig.add_subplot(gs[1,:])
rows=list(ABL); cols=[(m,s) for m in ['gap','density','fock'] for s in ['t8','t9','q7']]
Z=np.array([[AB[(AB.model==r)&(AB.set==s)][m+'_rel'].values[0] for (m,s) in cols] for r in rows])
im=ax.imshow(np.clip(Z,-80,80),cmap='RdBu_r',norm=TwoSlopeNorm(0,-80,80),aspect='auto')
for i in range(Z.shape[0]):
    for j in range(Z.shape[1]):
        v=Z[i,j]; ax.text(j,i,f'{v:+.0f}' if abs(v)>=0.5 else '0',ha='center',va='center',fontsize=6.5,color='white' if abs(v)>45 else 'black')
ax.set_yticks(range(len(rows))); ax.set_yticklabels([ABL[r] for r in rows],fontsize=7)
ax.set_xticks(range(9)); ax.set_xticklabels(['QM9-8','QM9-9','QM7']*3)
for j,lab in enumerate(['gap error','density error','Fock error']): ax.text(3*j+1,-0.9,lab,ha='center',va='bottom',fontsize=7)
for x in [2.5,5.5]: ax.axvline(x,color='white',lw=2)
ax.tick_params(length=0); ax.spines[:].set_visible(False)
cb=fig.colorbar(im,ax=ax,fraction=0.025,pad=0.01); cb.set_label('change vs QO2 (%)'); cb.set_ticks([-80,-40,0,40,80])
for a_,l in zip(fig.axes[:4],'abcd'): panel_letter(a_,l,dx=-0.33 if l!='d' else -0.3, dy=1.02 if l!='d' else 1.07)
fig.savefig(FIG+'/Figure7_learning_ablation.png',dpi=400)
from PIL import Image; im_=Image.open(FIG+'/Figure7_learning_ablation.png'); print('width in',im_.size[0]/400)
