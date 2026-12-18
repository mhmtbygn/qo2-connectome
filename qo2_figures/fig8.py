"""Manuscript Figure 7: physical self-consistency, solver cost and larger-basis transfer.
Reads qo2_results/physical_sto3g.csv.gz, qo2_results/tables/solver_summary.csv and
qo2_results/tables/basis_summary.csv (written by qo2_numbers.py). usage: python qo2_figures/fig8.py"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams.update({'font.size': 7, 'axes.titlesize': 7.5, 'axes.labelsize': 7, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
                     'legend.fontsize': 7, 'axes.spines.top': False, 'axes.spines.right': False, 'font.family': 'DejaVu Sans',
                     'savefig.dpi': 400, 'savefig.bbox': 'tight'})


def letter(ax, l):
    ax.text(-0.2, 1.04, l, transform=ax.transAxes, fontweight='bold', fontsize=8, va='bottom')


def make():
    P = pd.read_csv(OUT + '/physical_sto3g.csv.gz')
    ST = pd.read_csv(OUT + '/tables/solver_summary.csv')
    BT = pd.read_csv(OUT + '/tables/basis_summary.csv').set_index('model')
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.6))
    fig.subplots_adjust(hspace=0.55, wspace=0.42, left=0.1, right=0.97, top=0.94, bottom=0.1)
    # (a) physical commutator per model
    ax = axs[0, 0]
    order = ['two_build', 'omni44', 'qo2d', 'qo2']
    data = [P[P.model == m].comm.to_numpy() for m in order]
    bp = ax.boxplot(data, whis=(5, 95), showfliers=False, patch_artist=True, widths=0.6)
    for b, m in zip(bp['boxes'], order):
        b.set_facecolor(MODC[m]); b.set_alpha(0.85); b.set_edgecolor('black'); b.set_linewidth(0.6)
    for k in ['medians']:
        for l in bp[k]:
            l.set_color('black'); l.set_linewidth(1.0)
    ax.set_yscale('log'); ax.set_xticks(range(1, 5)); ax.set_xticklabels([MODL[m] for m in order])
    ax.set_ylabel('‖GD̂ − D̂G‖$_F$ (Hartree)')
    ax.set_title('QO2 has the smallest physical residual', loc='left')
    from matplotlib.ticker import FixedLocator, NullFormatter, NullLocator
    ax.yaxis.set_major_locator(FixedLocator([0.1, 0.2, 0.5, 1.0])); ax.yaxis.set_minor_locator(NullLocator())
    ax.set_yticklabels(['0.1', '0.2', '0.5', '1'])
    letter(ax, 'a')
    # (b) Davis-Kahan bound vs actual
    ax = axs[0, 1]
    x = P[P.model == 'qo2']
    ax.scatter(x.sin_to_aufbau, x.dk_bound, s=2, c=MODC['qo2'], alpha=0.35, lw=0, rasterized=True)
    lo, hi = 3e-3, 1.0
    ax.plot([lo, hi], [lo, hi], ls='--', c='black', lw=0.8)
    ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    ax.set_xlabel('actual ‖sin Θ‖$_F$ to aufbau space of G'); ax.set_ylabel('Davis–Kahan bound')
    ax.set_title('The bound holds for every molecule', loc='left')
    ax.text(0.96, 0.06, 'y = x', transform=ax.transAxes, ha='right', fontsize=7)
    letter(ax, 'b')
    # (c) solver protocols
    ax = axs[1, 0]
    VL = {'qo2_guess': 'Guess', 'insert': 'Insert', 'insert_gated': 'Gated', 'insert_blend': 'Blend'}
    levels = list(ST.level.unique())
    cols = {'STO-3G': '#2E86AB', 'def2-SVP': '#C0392B'}
    mk = {'STO-3G': 'o', 'def2-SVP': 's'}
    for j, lvl in enumerate(levels):
        d = ST[(ST.level == lvl) & (ST.variant != 'minao')].set_index('variant').loc[list(VL)]
        xs = np.arange(4) + (j - (len(levels) - 1) / 2) * 0.22
        ax.errorbar(xs, d.delta, yerr=[d.delta - d.lo, d.hi - d.delta], fmt=mk[lvl], color=cols[lvl], ms=4, capsize=2, lw=0.9, label=lvl)
    ax.axhline(0, color='black', lw=0.7, ls=':')
    ax.set_xticks(range(4)); ax.set_xticklabels(list(VL.values()))
    ax.set_ylabel('Δ Fock builds vs MINAO'); ax.legend(frameon=False, loc='upper right')
    ax.set_title('All changes within 0.2 builds', loc='left')
    letter(ax, 'c')
    # (d) def2-SVP accuracy
    ax = axs[1, 1]
    BL = {'two_build': 'Two builds', 'lin_extrap': 'Linear extrap.', 'sto3g_transfer': 'STO-3G coeff.', 'qo2d': 'QO2-D', 'qo2': 'QO2'}
    BC = {'two_build': MODC['two_build'], 'lin_extrap': '#8E6C8A', 'sto3g_transfer': '#E07A1F', 'qo2d': MODC['qo2d'], 'qo2': MODC['qo2']}
    BMk = {'two_build': 's', 'lin_extrap': 'P', 'sto3g_transfer': 'X', 'qo2d': 'v', 'qo2': 'o'}
    for m in BL:
        r = BT.loc[m]
        ax.scatter(r.fock, r.gap_mae, s=36, c=BC[m], marker=BMk[m], edgecolor='black', lw=0.5, zorder=3)
        dx, ha = (6, 'left')
        ax.annotate(BL[m], (r.fock, r.gap_mae), xytext=(dx, 2), textcoords='offset points', ha=ha, fontsize=7)
    ax.set_xscale('log'); ax.set_yscale('log')
    from matplotlib.ticker import FixedLocator, NullLocator
    ax.xaxis.set_major_locator(FixedLocator([20, 50, 100, 200])); ax.xaxis.set_minor_locator(NullLocator()); ax.set_xticklabels(['20', '50', '100', '200'])
    ax.yaxis.set_major_locator(FixedLocator([0.3, 1, 3])); ax.yaxis.set_minor_locator(NullLocator()); ax.set_yticklabels(['0.3', '1', '3'])
    ax.set_xlabel('Fock MAE (meV)'); ax.set_ylabel('gap MAE (eV)')
    ax.set_xlim(18, 400); ax.set_ylim(0.25, 7)
    ax.set_title('RHF/def2-SVP: refitting is required', loc='left')
    letter(ax, 'd')
    return fig


if __name__ == '__main__':
    fig = make()
    out = Path(FIG); out.mkdir(exist_ok=True)
    fig.savefig(out / 'Figure8_physical_basis.png')
    print('saved', out / 'Figure8_physical_basis.png')
