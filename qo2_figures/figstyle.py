"""Plain-matplotlib stand-ins for the styling helpers used when the figures were first drawn."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def apply_figure_style(sizes=(8, 7, 6.5)):
    base, mid, small = sizes
    plt.rcParams.update({'font.size': mid, 'axes.titlesize': base, 'axes.labelsize': base, 'xtick.labelsize': small,
                         'ytick.labelsize': small, 'legend.fontsize': mid, 'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.titleweight': 'normal', 'xtick.direction': 'out', 'ytick.direction': 'out', 'legend.frameon': False,
                         'savefig.dpi': 400, 'savefig.bbox': 'tight', 'pdf.fonttype': 42})


def panel_letter(ax, letter, dx=-0.18, dy=1.02, **kw):
    ax.text(dx, dy, letter, transform=ax.transAxes, fontweight='bold', fontsize=plt.rcParams['axes.titlesize'] + 1, va='bottom')


def set_frame(ax, style='open'):
    for s in ax.spines.values():
        s.set_visible(style != 'none')


def render_check(*a, **k):
    return {}
