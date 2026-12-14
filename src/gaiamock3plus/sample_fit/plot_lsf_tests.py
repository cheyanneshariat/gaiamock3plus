"""Summary figure of lsf_tests.py: a0 z-score and chi2/n of each fit, per scenario.  SIMULATION.
    python sample_fit/plot_lsf_tests.py RUN.jsonl OUT_PREFIX"""
import sys, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family': 'serif', 'mathtext.fontset': 'cm', 'font.size': 13, 'axes.labelsize': 15, 'xtick.direction': 'in',
                     'ytick.direction': 'in', 'xtick.top': True, 'ytick.right': True, 'legend.frameon': False})
rows = [json.loads(line) for line in open(sys.argv[1])]
groups = [('colour', 'colour\n(red neighbor)'), ('family', 'shape inside\nthe family'), ('gauss', 'shape outside\n(Gaussian)')]
fig, axes = plt.subplots(1, 2, figsize=(13, 5.0), layout='constrained')
rng = np.random.default_rng(0)
for gi, (name, glab) in enumerate(groups):
    sel = [r for r in rows if r['scenario'] == name]
    for fi, (col, mk) in enumerate((('#C0392B', 'x'), ('#1B6F7A', 'o'))):
        q = [r['fits'][fi] for r in sel]
        x = gi * 3 + fi + rng.uniform(-0.18, 0.18, len(q))
        z = np.array([(v['a0'] - 1.5) / v['sa0'] for v in q])
        axes[0].plot(x, np.clip(z, -12, 12), mk, color=col, ms=6, mfc='none' if mk == 'o' else col, label=q[0]['label'] if gi == 0 else None)
        axes[1].plot(x, [v['chi2_red'] for v in q], mk, color=col, ms=6, mfc='none' if mk == 'o' else col)
for ax in axes:
    ax.set_xticks([0.5, 3.5, 6.5], [g[1] for g in groups])
    ax.set_xlim(-0.7, 7.7)
axes[0].axhspan(-3, 3, color='0.92', zorder=0)
axes[0].set(ylabel='$a_0$ z-score (clipped at $\\pm$12)', ylim=(-13, 13))
axes[1].set(ylabel='$\\chi^2/n$ of all samples', yscale='log')
axes[1].axhline(1, color='0.6', lw=0.8)
h = [plt.Line2D([], [], color='#C0392B', marker='x', ls='', label='fixed LSF (colour-blind or nominal shape)'),
     plt.Line2D([], [], color='#1B6F7A', marker='o', mfc='none', ls='', label='true colours, or nominal + 4 shape modes')]
fig.legend(handles=h, loc='outside lower center', ncol=2, fontsize=11.5)
fig.savefig(sys.argv[2] + '.png', dpi=200)
fig.savefig(sys.argv[2] + '.pdf')
