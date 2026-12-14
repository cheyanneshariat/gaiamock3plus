"""Explain one retained simulated window/RV fit with small, ordered figures.

No orbit search is repeated. The only new fit is a three-parameter single-star
comparison in one CCD window. Outputs are additive and require a new directory.
"""
import argparse
import html
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import least_squares

from gaiamock3plus import gaiamock as gm
from gaiamock3plus import gaiamock_samples as gs
from gaiamock3plus import gaiamock_tertiary as gt
from gaiamock3plus.sample_fit import joint_rv as jr
from gaiamock3plus.sample_fit import native_plot
from gaiamock3plus.sample_fit.plot_rv_prototype import load_case, STYLE

BLUE = '#2166ac'
ORANGE = '#c87522'
GREEN = '#267a64'
RED = '#b2182b'


def build(directory, results, calibration):
    out = Path(directory)
    out.mkdir(parents=True, exist_ok=False)
    cf = gm.read_in_C_functions()
    bundle = load_case(results, 'nominal_g0', calibration, cf)
    d, fit = bundle['data'], bundle['joint_fit']
    p = np.asarray(fit['p'])
    truth = bundle['payload']['truth']
    X, Y = gt._orbit_basis(d['t'], *p[5:8], cf)
    ra_orb, dec_orb = p[9]*X+p[11]*Y, p[8]*X+p[10]*Y
    nb = gs._neighbor_from_parameters(p)
    ub, un = gs._positions(d['t'], d['psi'], d['plx_factor'], p[:5], ra_orb, dec_orb, nb)
    photo = gs._profile_window_photometry(p, d, cf)
    binary = photo['counts'][..., None] * gs._profile(d, d['x'], ub[:, None, None], 0, p)
    neighbor = photo['counts'][..., None] * 10**p[16] * gs._profile(d, d['x'], un[:, None, None], 1, p)
    model = binary + neighbor + photo['background'][..., None]
    np.testing.assert_allclose(model, photo['model'], rtol=1e-12, atol=1e-8)
    sep = un-ub
    # Same field of view holds the optical profile fixed for this comparison.
    candidates = np.flatnonzero(d['fov'] == 1)
    picks = [int(candidates[np.argmin(abs(sep[candidates]))]),
             int(candidates[np.argmax(abs(sep[candidates]))])]
    k = picks[1]
    records = []

    def save(fig, stem, title, text):
        fig.savefig(out / (stem+'.png'), dpi=220)
        fig.savefig(out / (stem+'.pdf'))
        plt.close(fig)
        (out / (stem+'.caption.txt')).write_text(text+'\n')
        records.append(dict(stem=stem, title=title, text=text))

    style = dict(STYLE, **{'font.size': 12, 'axes.labelsize': 14,
                         'xtick.labelsize': 11, 'ytick.labelsize': 11,
                         'legend.fontsize': 10})
    with plt.rc_context(style):
        xx = np.linspace(-500, 500, 2501)
        profile = gs._profile(d, xx, 0., 0, p, fov=1)
        profile /= profile.max()
        half = xx[profile >= .5]
        width = half[-1]-half[0]
        center = xx[np.argmax(profile)]
        gaussian = np.exp(-4*np.log(2)*((xx-center)/width)**2)
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.9), layout='constrained')
        for ax in axes:
            ax.plot(xx, profile, color=BLUE, lw=2, label='Calibrated profile')
            ax.plot(xx, gaussian, color='0.5', ls='--', lw=1.5, label='Gaussian comparison')
            ax.set_xlabel('Offset from the star [mas]')
        axes[0].set(xlim=(-230, 230), ylim=(0, 1.12), ylabel='Sample response / peak')
        axes[0].legend(loc='upper left', fontsize=9)
        axes[1].set(xlim=(-500, 500), yscale='log', ylim=(1e-4, 1.4), ylabel='Sample response / peak')
        axes[1].text(.97, .93, 'Faint wings', ha='right', va='top', transform=axes[1].transAxes)
        save(fig, '01_lsf', '1. How one star spreads its light',
             'A point source illuminates several Gaia samples. The line spread function (LSF) predicts this spread along the scan. '
             'These curves already include the integration across one sample. The left panel shows the core. '
             'The logarithmic right panel makes the faint wings visible. The dashed Gaussian has the same peak and full width at half maximum. '
             'It is a shape comparison, not a fitted alternative. This is the binary color in field of view 1. '
             'The adopted profile was calibrated with separate simulated isolated stars. Its starting shapes came from digitized EDR3 profiles with assumed far wings. '
             'Real Gaia calibration is still required. The target orbit must not freely absorb an incorrect light profile.')

        fig, axes = plt.subplots(2, 2, figsize=(10, 7.1), layout='constrained',
                                 gridspec_kw={'height_ratios': [1, 1.15]})
        for col, epoch in enumerate(picks):
            ax = axes[0, col]
            # Relative fitted sky position at the selected epoch, including motion.
            relra, reldec = gt.tertiary_offset(d['t'][epoch], nb['dra'], nb['ddec'],
                nb['pmra_rel'], nb['pmdec_rel'], nb['a_rel_ra'], nb['a_rel_dec'])
            rel = np.array([relra-ra_orb[epoch], reldec-dec_orb[epoch]])
            direction = np.array([np.sin(d['psi'][epoch]), np.cos(d['psi'][epoch])])
            projected = np.dot(rel, direction)*direction
            ax.plot([0, rel[0]], [0, rel[1]], color='0.85', lw=1)
            ax.plot([-90*direction[0], 90*direction[0]],
                    [-90*direction[1], 90*direction[1]], color='0.65', lw=1, label='Scan direction')
            ax.annotate('', xy=90*direction, xytext=70*direction,
                        arrowprops=dict(arrowstyle='->', color='0.65', lw=1))
            ax.plot([rel[0], projected[0]], [rel[1], projected[1]], '--', color=ORANGE, lw=1)
            ax.scatter(0, 0, s=60, color=BLUE, label='Inner binary')
            ax.scatter(*rel, s=45, color=ORANGE, marker='D', label='Neighbor')
            ax.scatter(*projected, s=55, facecolors='none', edgecolors=ORANGE)
            ax.set(xlabel=r'$\Delta\alpha\cos\delta$ [mas]', ylabel=r'$\Delta\delta$ [mas]',
                   xlim=(-130, 130), ylim=(-130, 130), aspect='equal')
            ax.text(.04, .95, f'Projected separation: {sep[epoch]:+.0f} mas',
                    transform=ax.transAxes, va='top', fontsize=10)
            if col == 0:
                ax.legend(loc='lower left', fontsize=8)
            ax = axes[1, col]
            x = d['x'][epoch, 0]-ub[epoch]
            ax.step(x, binary[epoch, 0]/1000, where='mid', color=BLUE, lw=1.5, label='Binary light')
            ax.step(x, neighbor[epoch, 0]/1000, where='mid', color=ORANGE, lw=1.5, label='Neighbor light')
            ax.step(x, model[epoch, 0]/1000, where='mid', color=GREEN, lw=2, label='Sum + background')
            ax.errorbar(x, d['counts'][epoch, 0]/1000, d['sigma'][epoch, 0]/1000,
                        fmt='.', ms=4, lw=.6, color='black')
            ax.set(xlabel='Along scan from the binary [mas]', ylabel=r'Counts per sample [$10^3$ e$^-$]',
                   ylim=(-.8, 24))
            if col == 0:
                ax.legend(loc='upper left', fontsize=9)
        save(fig, '02_scan_and_blend', '2. Why the same neighbor makes different blends',
             'The upper panels show the fitted sky positions at two actual epochs of this simulation. '
             'The gray line is Gaia\'s scan direction. The open orange circle marks the neighbor\'s projection onto that line. '
             'A neighbor separated on the sky can almost coincide with the binary along one scan. Another scan separates their light. '
             'Below are the corresponding 18-sample CCD windows. Black points are the simulated counts. '
             'Blue is the unresolved inner binary. Orange is the neighbor. Green is their sum plus the fitted background. '
             'All 18 samples are shown. Steps represent sample-integrated counts, not a continuous detector trace. '
             'Both epochs use field of view 1. Differences also include their actual orbital phase and sample centering.')

        x = d['x'][k, 0]
        y, sigma = d['counts'][k, 0], d['sigma'][k, 0]
        # A fair local comparison: independent centroid, normalization, background.
        def single(q):
            return 10**q[1]*gs._profile(d, x, q[0], 0, p, fov=int(d['fov'][k]))+q[2]
        trials = [least_squares(lambda q: (y-single(q))/sigma,
                            [ub[k]+shift, np.log10(photo['counts'][k, 0]*(1+10**p[16])), photo['background'][k, 0]],
                            x_scale=[60, 1, 20], max_nfev=200) for shift in (-100., 0., 100.)]
        opt = min(trials, key=lambda result: result.cost if result.success else np.inf)
        if not opt.success:
            raise RuntimeError('single-star illustration failed to converge')
        one = single(opt.x)
        res1, res2 = (y-one)/sigma, (y-model[k, 0])/sigma
        fig, axes = plt.subplots(2, 1, figsize=(8.8, 5.6), sharex=True, layout='constrained',
                                 gridspec_kw={'height_ratios': [1.8, 1]})
        axes[0].errorbar(x-ub[k], y/1000, sigma/1000, fmt='o', ms=4, color='black', lw=.8, label='Simulated data')
        axes[0].step(x-ub[k], one/1000, where='mid', color=RED, ls='--', lw=1.6, label='One-star fit')
        axes[0].step(x-ub[k], model[k, 0]/1000, where='mid', color=GREEN, lw=1.8, label='Binary + neighbor')
        axes[0].set_ylabel(r'Counts per sample [$10^3$ e$^-$]')
        axes[0].legend(loc='upper left')
        axes[1].axhspan(-1, 1, color='0.94')
        axes[1].axhline(0, color='0.5', lw=.7)
        axes[1].plot(x-ub[k], res1, 's--', ms=4, lw=1, color=RED)
        axes[1].plot(x-ub[k], res2, 'o-', ms=4, lw=1, color=GREEN)
        axes[1].set(xlabel='Along scan from the fitted binary [mas]', ylabel=r'(Data $-$ model) / $\sigma$')
        save(fig, '03_window_residuals', '3. Fit the light and inspect what remains',
             'This is the more separated window from step 2. A single-star model can move its center and change its brightness and background. '
             'It still cannot reproduce this blend with the adopted LSF. The red residuals show where it fails. '
             'The green prediction comes from the saved joint window and clean-RV fit. It models both light contributions. '
             'Residuals are divided by the supplied sample noise. The pale band spans one noise standard deviation. '
             'A low residual in one window does not establish a unique orbit. The shared orbit and neighbor parameters must explain every window. '
             'The displayed two-source positions are determined by the full data set. They were not fitted independently to these 18 points.')

        fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), layout='constrained')
        _, display = native_plot.plot_orbit(fit, d, cf, ax=axes[0])
        # Preserve the native projection while simplifying its artist styling.
        for line in axes[0].lines:
            line.set_color('0.65')
            line.set_linewidth(.7)
            line.set_markersize(2.5)
        axes[0].lines[2].set_visible(False)
        for pars, color, label, ls in [(p, GREEN, 'Fitted orbit', '-'),
            (np.array([0, 0, truth['plx'], 0, 0, truth['P'], truth['phi_p'], truth['eccentricity'],
                       truth['A'], truth['B'], truth['F'], truth['G']]), RED, 'Injected orbit', '--')]:
            tt = np.linspace(0, pars[5]/365.25, 500)
            xo, yo = gm.photocenter_orbit_2d_from_thiele_innes(tt, pars[2], pars[5], pars[7],
                        pars[6]*pars[5]/(2*np.pi), *pars[8:12], cf)
            axes[0].plot(xo, yo, color=color, label=label, ls=ls, lw=1.7)
        axes[0].set_xlabel(r'$\Delta\alpha\cos\delta$ [mas]')
        axes[0].set_ylabel(r'$\Delta\delta$ [mas]')
        axes[0].legend(loc='best', fontsize=9)
        baseline = ((p[0]+p[3]*display['t'])*np.sin(display['psi'])
                    +(p[1]+p[4]*display['t'])*np.cos(display['psi'])+p[2]*display['plx_factor'])
        predicted = native_plot._inner_prediction(p, display['t'], display['psi'], display['plx_factor'], cf)-baseline
        observed = display['ast_obs']-baseline
        axes[1].errorbar(predicted, observed, display['ast_err'], fmt='.', color='black', ms=4, lw=.7)
        limits = [min(observed-display['ast_err'])-.1, max(observed+display['ast_err'])+.1]
        axes[1].plot(limits, limits, color=GREEN, lw=1.6)
        axes[1].set(xlabel='Predicted orbital displacement [mas]', ylabel='Inferred orbital displacement [mas]',
                    xlim=limits, ylim=limits, aspect='equal')
        save(fig, '04_orbit', '4. One orbit must explain every scan',
             'The fitted model includes position, proper motion and parallax as well as the orbit. Those baseline terms are removed for this display. '
             'Left: GaiaMock\'s native sky-orbit view. The green orbit is fitted. The dashed red orbit was injected. '
             'Gray marks are model-conditioned projections of one-dimensional measurements. They are not independent two-dimensional positions. '
             'Right: the fitted along-scan orbital displacement compared with the deblended displacement inferred from the windows. '
             'Each point combines eight CCD windows from one transit for display. Agreement with the diagonal shows that the same orbit explains different scan directions and epochs. '
             'There are 53 transits and 7,632 fitted sample values. The point errors condition on the adopted LSF and neighbor. '
             'These are fit diagnostics, not independent validation. The fit itself uses all CCD samples.')

        rv = bundle['payload']['rv']
        rp = fit['rv_parameters']
        time = np.asarray(rv['t_day'])
        labels = np.asarray(rv['instrument'])
        offsets = np.array([rp['gamma_kms'][label] for label in labels])
        measured = np.asarray(rv['rv_kms'])-offsets
        prediction = jr.predict_rv(p, rv, rp, cf)-offsets
        dense = np.linspace(time.min(), time.max(), 1200)
        vr = dict(rv, t_day=dense, instrument=np.repeat('A', len(dense)), rv_kms=np.zeros(len(dense)), sigma_kms=np.ones(len(dense)))
        curve = jr.predict_rv(p, vr, rp, cf)-rp['gamma_kms']['A']
        fig, axes = plt.subplots(2, 1, figsize=(8.8, 5.3), sharex=True, layout='constrained',
                                 gridspec_kw={'height_ratios': [2, 1]})
        axes[0].plot(dense/365.25, curve, color=GREEN, lw=1.6, label='Shared orbit')
        for label, marker in [('A', 'o'), ('B', 's')]:
            mask = labels == label
            axes[0].errorbar(time[mask]/365.25, measured[mask], np.asarray(rv['sigma_kms'])[mask],
                            fmt=marker, color='black', ms=4, lw=.8, label=f'Instrument {label}')
            axes[1].errorbar(time[mask]/365.25, (measured-prediction)[mask], np.asarray(rv['sigma_kms'])[mask],
                            fmt=marker, color='black', ms=4, lw=.8)
        axes[0].set_ylabel(r'RV $-$ fitted offset [km s$^{-1}$]')
        axes[0].legend(loc='upper right', ncol=3, fontsize=9)
        axes[0].margins(y=.3)
        axes[1].axhline(0, color=GREEN, lw=1)
        axes[1].set(xlabel='Time from the reference epoch [yr]', ylabel=r'RV residual [km s$^{-1}$]')
        save(fig, '05_rv', '5. Velocities test the same orbital clock',
             'Clean velocities of an identified star constrain the same inner period, phase and eccentricity. '
             'The default prototype fits the RV amplitude independently of the photocenter size. '
             'The photocenter is the light-weighted position of the inner binary. Its displacement can be small even when the stars move rapidly. '
             'Instrument zero points have been subtracted separately here. The 24 simulated RVs each have an assumed 0.7 km/s uncertainty. '
             'This is not a prediction of Gaia RVS precision. Blended RVS spectra require the additional spectral model before entering this clean-component fit. '
             'This example recovers P = 401.36 ± 0.79 days and photocenter semimajor axis a0 = 1.501 ± 0.037 mas. '
             'The injected values are 400 days and 1.5 mas. These errors include local transfer of the independent LSF calibration covariance and remain conditional on the selected orbit mode. '
             'Masses are not inferred by this default fit.')

    summary = dict(simulation_only=True, case='nominal_g0', provenance=bundle['provenance'],
        selected_epochs=picks, projected_separation_mas=sep[picks].tolist(),
        single_window_one_star=dict(converged=bool(opt.success), chi2=float(res1@res1),
                                   centroid_shift_mas=float(opt.x[0]-ub[k])),
        single_window_two_sources=dict(chi2=float(res2@res2)),
        reconstruction_max_abs_error=float(np.max(abs(model-photo['model']))),
        sample_count=int(model.size), joint=bundle['row']['joint'], calibration=bundle['row']['joint_calibration'])
    (out/'provenance.json').write_text(json.dumps(summary, indent=2)+'\n')
    sections = []
    for record in records:
        sections.append(f'<section id="{record["stem"]}"><h2>{html.escape(record["title"])}</h2>'
                        f'<img src="{record["stem"]}.png" alt="{html.escape(record["title"])}">'
                        f'<p>{html.escape(record["text"])}</p><a href="{record["stem"]}.pdf">Download figure PDF</a></section>')
    body = '''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>How the Gaia window fit works</title><style>
body{font:18px/1.65 Georgia,serif;color:#20252b;background:white;max-width:1050px;margin:40px auto;padding:0 24px}
h1{font-size:32px}h2{font-size:24px}p{max-width:850px}section{padding:24px 0;border-top:1px solid #ddd}
img{width:100%;height:auto}a{color:#2166ac}nav{display:flex;gap:18px;flex-wrap:wrap;margin:20px 0}button{font:inherit;padding:6px 16px;background:white;border:1px solid #aaa;border-radius:5px;cursor:pointer}
.equation{padding:18px;background:#f5f7f8;font-size:21px} .navbuttons{position:sticky;bottom:0;background:#ffffffee;padding:12px;display:flex;justify-content:space-between;border-top:1px solid #ddd}
@media print{.navbuttons{display:none}section{break-inside:avoid}}
</style><h1>How the Gaia window fit works</h1>
<p>Follow one simulated binary through five steps. Its injected period is 400 days. Its photocenter semimajor axis is 1.5 mas. A neighbor lies about 100 mas away and has 30% of the binary's G-band flux. All figures use the same saved example.</p>
<p class="equation">Predicted sample light = binary light + neighbor light + background</p>
<p>At each trial orbit, the model projects both positions onto Gaia's scan direction. It shifts and scales their sample-integrated light profiles. It compares the sum with every measured sample. The fit adjusts the shared orbit and neighbor parameters across all observations. Each CCD window has its own fitted brightness scale and background.</p>
<nav>''' + ''.join(f'<a href="#{r["stem"]}">{i+1}. {html.escape(r["stem"][3:].replace("_", " "))}</a>' for i, r in enumerate(records)) + '</nav>'
    body += '\n'.join(sections)
    body += '''<section><h2>What establishes that this works?</h2><p>The plots show how one successful example behaves. Recovery tests repeat the experiment with different orbits, neighbors, noise and scan directions. Difficult cases need checks of competing periods and uncertainty profiles. An excellent residual alone cannot rule out an incorrect LSF, an alternative orbit or an overly strong prior.</p><p>The current model treats the unresolved inner binary as one point at its photocenter. The separate exact outer-orbit extension is needed when the tertiary's curvature matters. Real Gaia calibration and validation on native released products remain open.</p></section><div class="navbuttons"><button onclick="move(-1)">← Previous step</button><span id="position">Five steps</span><button onclick="move(1)">Next step →</button></div><script>
const steps=[...document.querySelectorAll('section[id]')];function move(delta){let current=steps.findIndex(s=>s.getBoundingClientRect().bottom>120);if(current<0)current=steps.length-1;if(steps[0].getBoundingClientRect().top>120)current=-1;const i=Math.max(0,Math.min(steps.length-1,current+delta));steps[i].scrollIntoView({behavior:'smooth'});document.querySelector('#position').textContent=`Step ${i+1} of ${steps.length}`;}
</script></html>'''
    (out/'walkthrough.html').write_text(body)
    (out/'README.md').write_text('# One simulated system, step by step\n\n'+'\n\n'.join(
        f'## {r["title"]}\n\n![{r["title"]}]({r["stem"]}.png)\n\n{r["text"]}' for r in records)+'\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output')
    parser.add_argument('--results', default='../work/window_rv_20261103/rv_final')
    parser.add_argument('--calibration', default='examples/isolated_star_calibration_simulation_v1.npz')
    args = parser.parse_args()
    build(args.output, args.results, args.calibration)
