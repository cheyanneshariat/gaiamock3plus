"""Figures of the 2D-window sample fit (G < 13).  SIMULATION.
    python sample_fit/plot_windows_2d.py window OUT_PREFIX [quick]   two 2D windows (G = 11; neighbor at 300 mas, and at 1000 mas on the AC
                                                                     edge): data, best-fit model (search_samples) and residuals
    python sample_fit/plot_windows_2d.py summary GRID.jsonl OUT_PREFIX   a0 z-scores, flux-ratio and neighbor-position errors against separation
"""
import os, sys, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.patches import Rectangle

plt.rcParams.update({'font.family': 'serif', 'mathtext.fontset': 'cm', 'font.size': 13, 'axes.labelsize': 15, 'xtick.direction': 'in',
                     'ytick.direction': 'in', 'xtick.top': True, 'ytick.right': True, 'legend.frameon': False})
C_BIN, C_NB = 'k', '#E87D20'
# the cases of the window figure: (rho, f, seed of windows_2d_test.py run at G = 11, target AL and AC offset of the neighbor in the window)
CASES = [(300.0, 0.5, 11101, (250.0, 0.0)), (1000.0, 0.5, 13101, (0.0, 1120.0))]


def window(prefix, quick=False):
    import one_system as os1
    import windows_2d_test as w2
    gm, gt, gs = os1.gm, os1.gt, os1.gs
    cf = gm.read_in_C_functions()
    fig = plt.figure(figsize=(12.0, 7.4 * len(CASES)), layout='constrained')
    for sub, (rho, f, seed, (s_al, s_ac)) in zip(fig.subfigures(len(CASES), 1, hspace=0.04), CASES):
        axes = sub.subplots(1, 3)
        d, nb, prior, truth = os1.make_system(rho, f, seed, cf, g_mag=11.0, window='2d')
        if quick:                                                         # development only: the fit from the true parameters
            fit = gs.fit_samples(d, dict(zip(gs.NAMES, w2.truth_vector(d, nb, truth, cf))), cf, prior=w2._prior(prior))
        else:
            fit, _ = gs.search_samples(d, cf, prior=w2._prior(prior))
        p = fit['p']
        X, Y = gt._orbit_basis(d['t'], p[5], p[6], p[7], cf)
        A, B, F, G = p[8:12]
        nbp = dict(dra=p[12], ddec=p[13], pmra_rel=p[14], pmdec_rel=p[15])
        u_b, u_n = gs._positions(d['t'], d['psi'], d['plx_factor'], p[:5], B * X + G * Y, A * X + F * Y, nbp)
        v_b, v_n = gs._ac_positions(d['t'], d['psi'], d['plx_factor_ac'], p[:5], B * X + G * Y, A * X + F * Y, nbp)
        k = int(np.argmin(np.hypot(np.abs(u_n - u_b) - s_al, (np.abs(v_n - v_b) - s_ac) / 3)))
        c = 0
        model = gs.model_counts(p, d, cf)[k, c]
        data, sig = d['counts'][k, c], d['sigma'][k, c]
        x0, z0 = d['x'][k, c].mean(), d['z'][k, c].mean()
        ext = (-gs.N_SAMPLES / 2 * gs.PIX, gs.N_SAMPLES / 2 * gs.PIX, -gs.N_AC / 2 * gs.AC_PIX, gs.N_AC / 2 * gs.AC_PIX)
        norm = LogNorm(vmin=max(1.0, np.percentile(model, 2)), vmax=max(data.max(), model.max()))
        frac_in = gs.ac_profile(d['z'][k, c], v_n[k]).sum() * gs.pixel_profile(d['x'][k, c], u_n[k]).sum()
        for col, (img, title) in enumerate(((data, 'data'), (model, 'best-fit model'), ((data - model) / sig, r'(data $-$ model) / $\sigma$'))):
            ax = axes[col]
            if col < 2:
                im = ax.imshow(np.clip(img, norm.vmin, None), origin='lower', extent=ext, norm=norm, cmap='magma', interpolation='nearest')
            else:
                im2 = ax.imshow(img, origin='lower', extent=ext, vmin=-4, vmax=4, cmap='RdBu_r', interpolation='nearest')
            ax.add_patch(Rectangle(ext[::2], ext[1] - ext[0], ext[3] - ext[2], fill=False, lw=1.0, color='0.4'))
            ax.plot(u_b[k] - x0, v_b[k] - z0, '+', color=C_BIN if col == 2 else 'w', ms=16, mew=2.2, clip_on=False)
            ax.plot(u_n[k] - x0, v_n[k] - z0, 'x', color=C_NB, ms=13, mew=2.4, clip_on=False)
            ax.set_xlim(-620, 620)
            ax.set_ylim(-1300, 1300)
            ax.set_aspect('equal')
            ax.set_xlabel('along scan [mas]')
            if col == 0:
                ax.set_ylabel('across scan [mas]')
            ax.set_title(title, fontsize=14)
        cb = sub.colorbar(im, ax=axes[:2], location='right', shrink=0.85, pad=0.01)
        cb.set_label('counts per pixel')
        cb2 = sub.colorbar(im2, ax=axes[2], location='right', shrink=0.85, pad=0.01)
        cb2.set_label(r'residual [$\sigma$]')
        sub.suptitle('$G$ = 11 binary, neighbor at %.0f mas with $f$ = %.1f (%.0f %% of its light in this window); all samples: $\\chi^2/n$ = %.3f'
                     % (rho, f, 100 * frac_in, fit['chi2'] / fit['n']), fontsize=14)
        if sub is fig.subfigs[0]:
            axes[2].plot([], [], '+', color=C_BIN, ms=12, mew=2, label='binary photocenter')
            axes[2].plot([], [], 'x', color=C_NB, ms=10, mew=2, label='neighbor')
            sub.legend(loc='outside lower center', ncol=2, fontsize=12, handletextpad=0.3)
    for ext_ in ('png', 'pdf'):
        fig.savefig('%s.%s' % (prefix, ext_), dpi=180)


def summary(path, prefix):
    rows = [json.loads(line) for line in open(path)]
    import windows_2d_test as w2
    style = {(11.0, 0.2): ('o', '#1B6F7A', 0.87), (11.0, 0.5): ('s', '#1B6F7A', 0.955), (12.5, 0.2): ('o', '#C0392B', 1.045), (12.5, 0.5): ('s', '#C0392B', 1.14)}
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), layout='constrained')
    for (g, f), (m, col, off) in style.items():
        c = [r for r in rows if r['g'] == g and r['f_true'] == f]
        if not c:
            continue
        rho = np.array([r['rho'] for r in c]) * off                         # small horizontal offsets per group (log axis)
        okp = np.array([abs(r['P'] / r['P_true'] - 1) < 0.05 for r in c])
        z = np.array([(r['a0'] - r['a0_true']) / r['sa0'] for r in c])
        lab = '$G$ = %.1f, $f$ = %.1f' % (g, f)
        axes[0].plot(rho[okp], z[okp], m, color=col, mfc='none' if f == 0.2 else col, ms=6, label=lab)
        axes[0].plot(rho[~okp], np.clip(z[~okp], -6, 6), m, color='0.5', ms=6)
        ferr = 100 * np.array([abs(r['f'] / r['f_true'] - 1) for r in c])
        axes[1].plot(rho, ferr, m, color=col, mfc='none' if f == 0.2 else col, ms=6)
        perr = np.array([np.hypot(r['dra'] - r['dra_true'], r['ddec'] - r['ddec_true']) for r in c])
        axes[2].plot(rho, perr, m, color=col, mfc='none' if f == 0.2 else col, ms=6)
    axes[0].axhspan(-1, 1, color='0.9', zorder=0)
    for y in (-3, 3):
        axes[0].axhline(y, color='0.5', ls='--', lw=1)
    axes[0].set_ylabel(r'$a_0$ error / $\sigma(a_0)$')
    axes[0].set_ylim(-5, 5)
    axes[1].set_yscale('log')
    axes[1].set_ylabel('flux-ratio error [%]')
    axes[2].set_yscale('log')
    axes[2].set_ylabel('neighbor position error [mas]')
    for ax in axes:
        ax.set_xscale('log')
        ax.set_xticks(w2.RHO)
        ax.set_xticklabels(['%.0f' % r for r in w2.RHO])
        ax.minorticks_off()
        ax.set_xlabel('neighbor separation [mas]')
        ax.set_xlim(75, 1400)
    axes[0].legend(loc='lower left', fontsize=10.5, ncol=2, columnspacing=0.8, handletextpad=0.2)
    for ext_ in ('png', 'pdf'):
        fig.savefig('%s.%s' % (prefix, ext_), dpi=180)


if __name__ == '__main__':
    if sys.argv[1] == 'window':
        window(sys.argv[2], quick='quick' in sys.argv[3:])
    else:
        summary(sys.argv[2], sys.argv[3])
