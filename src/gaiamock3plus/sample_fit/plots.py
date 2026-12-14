"""Figures of the sample-fit prototype.  SIMULATION.
    python sample_fit/plots.py windows RHO F SEED OUT_PREFIX      data against best-fit model for a few windows of one system
    python sample_fit/plots.py batch OUT_PREFIX NOMINAL.jsonl [MISMATCH.jsonl]   a0 z rms and flux-ratio error against separation
"""
import os, sys, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams.update({'font.family': 'serif', 'mathtext.fontset': 'cm', 'font.size': 13, 'axes.labelsize': 15, 'xtick.direction': 'in',
                     'ytick.direction': 'in', 'xtick.top': True, 'ytick.right': True, 'legend.frameon': False})
C_BIN, C_NB, C_MODEL, C_CEN, C_SAM = '0.35', '#E87D20', '#1B6F7A', '0.45', '#1B6F7A'


def windows(rho, f, seed, prefix):
    import one_system as os1
    gm, gt, gs = os1.gm, os1.gt, os1.gs
    cf = gm.read_in_C_functions()
    d, nb, prior, truth = os1.make_system(rho, f, seed, cf)
    t, psi, pf, obs, err = gs.window_centroids(d)
    cfit, key, _ = gt.fit_tertiary_cascade(t, psi, pf, obs, err, cf, prior, window=18, binned=False)
    sp = {'dra': prior['dra'], 'ddec': prior['ddec'], 'log10_f': (np.log10(prior['flux_ratio'][0]), 0.2 / np.log(10))}
    fit = gs.fit_samples(d, gs.start_from_centroid_fit(cfit, d), cf, prior=sp)
    p = fit['p']
    model = gs.model_counts(p, d, cf)
    # the binary's and the neighbor's parts of the model, and their positions
    X, Y = gt._orbit_basis(d['t'], *p[5:8], cf)
    A, B, F, G = p[8:12]
    u_b, u_n = gs._positions(d['t'], d['psi'], d['plx_factor'], p[:5], B * X + G * Y, A * X + F * Y,
                             dict(dra=p[12], ddec=p[13], pmra_rel=p[14], pmdec_rel=p[15]))
    N, fr = 10 ** p[17], 10 ** p[16]
    s = u_n - u_b
    picks = [int(np.argmin(np.abs(np.abs(s) - q))) for q in (5.0, np.median(np.abs(s)), np.max(np.abs(s)))]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.2), layout='constrained', gridspec_kw=dict(height_ratios=(2.2, 1)), sharex='col')
    for col, k in enumerate(picks):
        c = 0
        x = d['x'][k, c] - u_b[k]
        ax = axes[0, col]
        ax.errorbar(x, d['counts'][k, c], d['sigma'][k, c], fmt='o', color='k', ms=4, lw=.8, label='data (one CCD window)')
        ax.step(x, model[k, c], where='mid', color=C_MODEL, lw=2, label='best-fit model')
        ax.step(x, N * gs.pixel_profile(d['x'][k, c], u_b[k]) + p[18], where='mid', color=C_BIN, lw=1.2, ls='--', label='binary part')
        ax.step(x, N * fr * gs.pixel_profile(d['x'][k, c], u_n[k]) + p[18], where='mid', color=C_NB, lw=1.2, ls='--', label='neighbor part')
        ax.set_title('t = %.2f yr: neighbor at %+.0f mas' % (d['t'][k], s[k]), fontsize=13)
        ax.set_xlim(-330, 330)
        ax = axes[1, col]
        ax.errorbar(x, (d['counts'][k, c] - model[k, c]) / d['sigma'][k, c], 1.0, fmt='o', color='k', ms=4, lw=.8)
        ax.axhline(0, color='0.6', lw=.8)
        ax.set_ylim(-4, 4)
        ax.set_xlabel('along scan from the binary [mas]')
    axes[0, 0].set_ylabel('counts per sample [e$^-$]')
    axes[1, 0].set_ylabel('(data $-$ model) / $\\sigma$')
    axes[0, 0].legend(loc='upper left', fontsize=11)
    fig.savefig(prefix + '.png', dpi=200)
    fig.savefig(prefix + '.pdf')
    print('system: rho %.0f mas, f %.2f, seed %d | sample fit a0 %.3f +- %.3f (true %.3f), f %.3f +- %.3f, chi2/n %.3f over %d samples | centroid a0 %.3f +- %.3f'
          % (rho, f, seed, fit['a0_mas'], fit['sigma_a0_mas'], truth['a0'], fit['flux_ratio'], fit['sigma_flux_ratio'], fit['chi2'] / fit['n'], fit['n'],
             cfit['a0_mas'], cfit['sigma_a0_mas']))


def batch(prefix, paths):
    from batch import RHO, FLUX
    sets = [(p, [json.loads(line) for line in open(p)]) for p in paths]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), layout='constrained')
    styles = {0.1: 'o', 0.5: 's'}
    for si, (path, rows) in enumerate(sets):
        tag = 'true LSF 3 % wider, width fitted' if 'lsf' in os.path.basename(path) else 'LSF known'
        for f in FLUX:
            for k, col, ls in (('centroid', C_CEN, '--'), ('samples', C_SAM, '-')):
                if si > 0 and k == 'centroid':
                    continue
                zr, fe, rr = [], [], []
                for rho in RHO:
                    sel = [r for r in rows if r['rho'] == rho and r['f'] == f]
                    ok = [r for r in sel if abs(r[k]['P'] / r['truth']['P'] - 1) < 0.05]
                    if not sel:
                        continue
                    z = np.array([(r[k]['a0'] - r['truth']['a0']) / r[k]['sa0'] for r in ok])
                    zr.append(np.sqrt(np.mean(z ** 2)) if len(z) else np.nan)
                    fe.append(np.median([abs(r[k]['f'] / f - 1) for r in sel]) * 100)
                    rr.append(rho)
                lab = ('centroid route' if k == 'centroid' else 'sample fit' + ('' if si == 0 else ', ' + tag)) + ', $f$ = %.1f' % f
                mfc = 'none' if si > 0 else col
                axes[0].plot(rr, zr, ls=ls if si == 0 else ':', marker=styles[f], color=col, mfc=mfc, label=lab)
                axes[1].plot(rr, fe, ls=ls if si == 0 else ':', marker=styles[f], color=col, mfc=mfc)
    axes[0].axhline(1, color='0.7', lw=.8)
    axes[0].set(xscale='log', xlabel='neighbor separation [mas]', ylabel='$a_0$ z-score rms', ylim=(0, None))
    axes[1].set(xscale='log', yscale='log', xlabel='neighbor separation [mas]', ylabel='flux-ratio error, median [%]')
    for ax in axes:
        ax.set_xticks(RHO, [str(int(r)) for r in RHO])
        ax.minorticks_off()
    fig.legend(*axes[0].get_legend_handles_labels(), loc='outside lower center', ncol=3, fontsize=10.5)
    fig.savefig(prefix + '.png', dpi=200)
    fig.savefig(prefix + '.pdf')


if __name__ == '__main__':
    if sys.argv[1] == 'windows':
        windows(float(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4]), sys.argv[5])
    else:
        batch(sys.argv[2], sys.argv[3:])
