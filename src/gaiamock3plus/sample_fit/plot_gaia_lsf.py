"""Figures of the Gaia-LSF tests (SIMULATION).
    python sample_fit/plot_gaia_lsf.py results OUT_PREFIX GRID.jsonl CONFIG[,CONFIG...]    a0 z, flux-ratio error, chi2/n per fit configuration
    python sample_fit/plot_gaia_lsf.py basis OUT_PREFIX                                    Gaia-like basis: nominal, modes, explained variance
"""
import os, sys, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
LABELS = dict(true='true LSF (control)', nominal='colour LSF, nothing fitted', modes4='colour + 4 modes, 1 origin',
              shift_fov='colour + origin per FOV', modes4_fovshift='colour + 4 modes, origin per FOV', modes4_fov='colour + 4 modes per FOV',
              gaiaH='Gaia H0-H3, 1 origin', gaiaH_fov='Gaia H0-H3 per FOV')


def label(c):
    if c in LABELS:
        return LABELS[c]
    k, bset, _ = c[3:].split('_')
    return 'Gaia-like basis, %s modes per FOV%s' % (k, dict(full='', colhold=' (colours held out)', fovhold=' (FOV2 held out)')[bset])


def _style():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family': 'serif', 'mathtext.fontset': 'cm', 'font.size': 12, 'axes.labelsize': 13, 'xtick.direction': 'in',
                         'ytick.direction': 'in', 'xtick.top': True, 'ytick.right': True, 'legend.frameon': False})
    return plt


def results(prefix, paths, configs):
    plt = _style()
    rows = [json.loads(line) for p in paths for line in open(p)]
    rows = [r for r in rows if 'P' in r and r['a0_true'] > 0]
    rhos = sorted({r['rho'] for r in rows})
    cols = dict(zip(rhos, plt.cm.viridis(np.linspace(0.0, 0.85, len(rhos)))))
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 0.55 * len(configs) + 2.0), sharey=True, layout='constrained')
    for i, c in enumerate(configs):
        q = [r for r in rows if r['config'] == c]
        y = len(configs) - 1 - i
        for r in q:
            jit = y + 0.32 * (rhos.index(r['rho']) - (len(rhos) - 1) / 2) / len(rhos) + (0.04 if r['f_true'] > 0.3 else -0.04)
            okP = abs(r['P'] / r['P_true'] - 1) < 0.05
            mk = 'o' if r['f_true'] > 0.3 else 's'
            z = (r['a0'] - 1.5) / r['sa0']
            axes[0].plot(z, jit, mk, ms=4.5, mfc=cols[r['rho']] if okP else 'none', mec=cols[r['rho']], mew=1.0)
            axes[1].plot(abs(r['f'] / r['f_true'] - 1), jit, mk, ms=4.5, mfc=cols[r['rho']], mec=cols[r['rho']])
            axes[2].plot(r['chi2_red'], jit, mk, ms=4.5, mfc=cols[r['rho']], mec=cols[r['rho']])
    axes[0].axvspan(-3, 3, color='0.9', zorder=0)
    axes[0].set_xscale('symlog', linthresh=3)
    zt = [-10, -3, 0, 3, 10, 30, 100]
    axes[0].set_xticks(zt)
    axes[0].set_xticklabels([str(v) for v in zt])
    axes[0].xaxis.set_minor_locator(plt.NullLocator())
    axes[0].set_xlabel(r'$a_0$ z-score (open: wrong period)')
    axes[1].set_xscale('log')
    axes[1].set_xlabel(r'$|f_{\rm fit} / f - 1|$')
    axes[2].set_xscale('log')
    axes[2].set_xlabel(r'$\chi^2 / n$')
    axes[2].axvline(1, color='0.6', lw=0.8)
    axes[0].set_yticks(range(len(configs)))
    axes[0].set_yticklabels([label(c) for c in configs[::-1]])
    axes[0].set_ylim(-0.6, len(configs) - 0.4)
    for ax in axes:
        for y in range(len(configs) - 1):
            ax.axhline(y + 0.5, color='0.85', lw=0.6)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], ls='', marker='o', color=cols[r], label='%g mas' % r) for r in rhos]
    h += [Line2D([], [], ls='', marker='s', color='0.4', label=r'$f = 0.1$'), Line2D([], [], ls='', marker='o', color='0.4', label=r'$f = 0.5$')]
    fig.legend(handles=h, loc='outside lower center', ncol=len(h), fontsize=11)
    for ext in ('png', 'pdf'):
        fig.savefig('%s.%s' % (prefix, ext), dpi=150)


def basis(prefix):
    plt = _style()
    from gaiamock3plus import gaiamock_samples as gs
    sets = dict(full=dict(), colhold=dict(nus=(1.24, 1.60, 1.72)), fovhold=dict(fovs=(1,)))
    B = {k: gs.gaia_like_basis(**v) for k, v in sets.items()}
    u = gs._GRID01 / gs.PIX
    sel = np.abs(u) <= 8
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4), layout='constrained')
    b = B['full']
    for fov, ls in ((1, '-'), (2, '--')):
        axes[0].plot(u[sel], gs.gaia_lsf_density(1.48, fov)[sel], color='0.55', lw=1.3, ls=ls, label='Gaia EDR3 FOV%d' % fov)
    axes[0].plot(u[sel], gs._table_nominal(dict(nu=b['nu'], nominal=b['nominal']), 1.48)[sel], color='k', lw=1.3, label='basis nominal')
    axes[0].set_xlabel('$u$ (pix)')
    axes[0].set_ylabel(r'$L(u)$ (pix$^{-1}$), $\nu_{\rm eff} = 1.48$')
    axes[0].legend(fontsize=10.5, loc='upper right')
    cols = plt.cm.viridis(np.linspace(0, 0.85, 4))
    for k in range(4):
        axes[1].plot(u[sel], b['modes'][k][sel], color=cols[k], lw=1.3, label='mode %d' % (k + 1))
    axes[1].axhline(0, color='0.7', lw=0.7)
    axes[1].set_xlabel('$u$ (pix)')
    axes[1].set_ylabel(r'mode (pix$^{-1}$, 1$\sigma$ of the family)')
    axes[1].legend(fontsize=10.5, loc='lower left')
    for (k, v), c, mk in zip(B.items(), ('k', '#2B83BA', '#D7191C'), ('o', 's', '^')):
        n = np.arange(1, 11)
        axes[2].plot(n, 1 - np.cumsum(v['explained'][:10]), mk + '-', color=c, ms=4.5, lw=1.0,
                     label=dict(full='all 10 curves', colhold='colours 1.24, 1.60, 1.72', fovhold='FOV1 only')[k])
    axes[2].set_yscale('log')
    axes[2].set_xlabel('number of modes')
    axes[2].set_ylabel('unexplained variance fraction')
    axes[2].legend(fontsize=10.5, loc='upper right', title='training set', title_fontsize=10.5)
    for ext in ('png', 'pdf'):
        fig.savefig('%s.%s' % (prefix, ext), dpi=150)
    for k, v in B.items():
        print(k, 'explained', np.round(v['explained'][:8], 5), 'cumulative', np.round(np.cumsum(v['explained'][:8]), 5))


if __name__ == '__main__':
    if sys.argv[1] == 'results':
        results(sys.argv[2], sys.argv[3:-1], sys.argv[-1].split(','))
    else:
        basis(sys.argv[2])
