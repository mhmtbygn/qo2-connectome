"""Figure 5: explanations of QO2 on the test sets.
usage: python qo2_figures/fig5.py   (reads qo2_results/, writes figs/Figure_XAI.png)"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import *
from figstyle import apply_figure_style, panel_letter, set_frame, render_check
import matplotlib.pyplot as plt, matplotlib as mpl
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Circle, Patch
apply_figure_style(sizes=(8,7,6.5))
TL=[t.replace('𝓑',r'$\mathcal{B}$') for t in TERMS]
T=pd.read_csv(OUT+'/xai_terms_long.csv.gz'); Aq=pd.read_csv(OUT+'/xai_atoms.csv.gz'); ex=json.load(open(OUT+'/xai_example.json'))
el=pd.read_csv(OUT+'/xai_element_groups_t9.csv',index_col=0)
ts=T.groupby(['set','term']).agg(share=('share','mean'),gap=('gap','mean')).reset_index()
piv=ts.pivot(index='term',columns='set',values='share'); top=piv['t9'].sort_values(ascending=False).head(12).index[::-1]
a9=Aq[Aq.set=='t9']
fig=plt.figure(figsize=(7.2,5.6)); gs=fig.add_gridspec(2,3,hspace=0.55,wspace=0.75,left=0.16,right=0.95,top=0.95,bottom=0.08,width_ratios=[1.15,0.9,1.05])
ax=fig.add_subplot(gs[0,0]); y=np.arange(len(top))
ax.barh(y,piv.loc[top,'t9']*100,color=[GROUPC[term_group(k)] for k in top],height=0.7)
ax.scatter(piv.loc[top,'t8']*100,y,marker='|',color='k',s=25,lw=1,zorder=3)
ax.scatter(piv.loc[top,'q7']*100,y,marker='x',color='k',s=10,lw=0.7,zorder=3)
ax.set_yticks(y); ax.set_yticklabels([TL[k] for k in top],fontsize=6.5); ax.set_xlabel('share of density change (%)')
ax.set_title('Stable term ranking',loc='left')
ax.legend(handles=[Patch(color=v,label=k) for k,v in GROUPC.items()]+[plt.Line2D([],[],marker='|',ls='',color='k',label='QM9-8'),plt.Line2D([],[],marker='x',ls='',color='k',ms=3,label='QM7')],frameon=False,fontsize=6,loc='lower right',borderaxespad=0,handlelength=1)
ax=fig.add_subplot(gs[0,1]); T['group']=T.term.map(term_group)
gg=T.groupby(['set','group','id']).gap.sum().groupby(['set','group']).mean().unstack()*1000
groups=list(GROUPC); sets=['t8','t9','q7']; w=0.25
for j,s in enumerate(sets):
    ax.barh(np.arange(4)+(j-1)*w,gg.loc[s,groups],height=w,color=[GROUPC[g] for g in groups],alpha=[0.45,1.0,0.7][j],edgecolor='k',lw=0.3)
ax.set_yticks(range(4)); ax.set_yticklabels(groups,fontsize=6.5); ax.axvline(0,color='k',lw=0.5); ax.set_xlabel('gap contribution (meV)')
ax.set_title('Gap opened by updates',loc='left')
for j,s in enumerate(sets): ax.text(1500,3+(j-1)*w,SETL[s],fontsize=6,va='center',ha='left')
ax.set_xlim(-300,2050)
ax=fig.add_subplot(gs[0,2]); cols=['q_'+g for g in groups]+['dq_pred','dq_ref']; E=['H','C','N','O','F']
Z=el.loc[E,cols].to_numpy()*1000
im=ax.imshow(Z,cmap='RdBu_r',norm=TwoSlopeNorm(0,-170,170),aspect='auto')
for i in range(Z.shape[0]):
    for j in range(Z.shape[1]): ax.text(j,i,f'{Z[i,j]:.0f}',ha='center',va='center',fontsize=6.3,color='white' if abs(Z[i,j])>110 else 'black')
ax.set_yticks(range(5)); ax.set_yticklabels(E); ax.set_xticks(range(len(cols))); ax.set_xticklabels(['inherited','return','dens.-coupled','dist. split','sum','converged'],rotation=45,ha='right',fontsize=6.5)
ax.axvline(3.5,color='white',lw=2); set_frame(ax,'none'); ax.tick_params(length=0)
ax.set_title('Charge per atom (me)',loc='left')
ax=fig.add_subplot(gs[1,0])
hb=ax.hexbin(a9.dq_ref,a9.dq_pred,gridsize=45,bins='log',cmap='Greys',mincnt=1,linewidths=0)
lo=min(a9.dq_ref.min(),a9.dq_pred.min())-0.03; hi=max(a9.dq_ref.max(),a9.dq_pred.max())+0.03; lim=[lo,hi]
ax.plot(lim,lim,'k--',lw=0.6); ax.set_xlim(lim); ax.set_ylim(lim)
r=np.corrcoef(a9.dq_ref,a9.dq_pred)[0,1]; ax.text(0.04,0.95,f'r = {r:.2f}\n{len(a9):,} atoms',transform=ax.transAxes,va='top',fontsize=6.5)
ax.set_xlabel('converged Δq (e)'); ax.set_ylabel('predicted Δq (e)'); ax.set_title('Atomic charges, QM9-9',loc='left')
ax=fig.add_subplot(gs[1,1:]); pos=np.array(ex['pos']); z=ex['z']; heavy=ex['heavy']; dqp=np.array(ex['dq_pred']); dqr=np.array(ex['dq_ref'])
for b0,b1,o in ex['bonds']:
    if z[b0]=='H' or z[b1]=='H': continue
    p0,p1=pos[b0],pos[b1]; d=p1-p0; nrm=np.array([-d[1],d[0]])/np.linalg.norm(d)
    offs=[0] if o==1 else ([-0.07,0.07] if o==2 else ([-0.1,0,0.1] if o==3 else [-0.05,0.05]))
    for of in offs: ax.plot([p0[0]+of*nrm[0],p1[0]+of*nrm[0]],[p0[1]+of*nrm[1],p1[1]+of*nrm[1]],color='#555',lw=1,zorder=1)
cm=mpl.colormaps['RdBu_r']; nrm_=TwoSlopeNorm(0,-0.15,0.15)
for i in heavy:
    ax.add_patch(Circle(pos[i],0.28,fc=cm(nrm_(dqp[i])),ec='k',lw=0.5,zorder=3))
    ax.text(*pos[i],z[i],ha='center',va='center',fontsize=7,fontweight='bold',zorder=4,color='white' if abs(dqp[i])>0.09 else 'black')
    ax.text(pos[i][0],pos[i][1]-0.36,f'{dqp[i]*1000:+.0f} ({dqr[i]*1000:+.0f})',ha='center',va='top',fontsize=6.2,zorder=5,bbox=dict(fc='white',ec='none',pad=0.4,alpha=0.85))
ax.set_aspect('equal'); ax.axis('off'); ax.margins(0.12)
ax.set_title(f'QM9 {ex["id"]}: predicted (converged) Δq in me',loc='left')
sm=mpl.cm.ScalarMappable(norm=nrm_,cmap=cm); cb=fig.colorbar(sm,ax=ax,fraction=0.025,pad=0.0,shrink=0.8); cb.set_label('predicted Δq (e)')
for a_,l in zip(fig.axes[:5],'abcde'): panel_letter(a_,l,dx=-0.35 if l in 'ad' else -0.2)
fig.savefig(FIG+'/Figure_XAI.png',dpi=400)
