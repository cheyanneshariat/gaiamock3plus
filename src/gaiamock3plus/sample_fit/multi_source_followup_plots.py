"""Render saved multi-neighbor diagnostics without running a fit."""
import argparse
import gzip
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from gaiamock3plus import gaiamock_samples as gs
from gaiamock3plus.sample_fit import empirical_lsf as el

ROOT = Path(__file__).resolve().parents[1]
BLUE, ORANGE, GREEN = '#3B6E8F', '#C07A36', '#43836B'


def read(path):
    with gzip.open(path, 'rt') as stream:
        return json.load(stream)


def export(fig, out, name, caption):
    fig.savefig(out/(name+'.png'), dpi=250)
    fig.savefig(out/(name+'.pdf'))
    (out/(name+'.caption.txt')).write_text(caption+'\n')
    plt.close(fig)


def calibration_plots(work, out):
    calibration = el.load_calibration(work/'calibration_v2/calibration.npz')
    x = gs._GRID01
    nu = 1.48
    raw = gs.gaia_lsf_density(nu, 1)
    true = .975*raw+.025*np.interp(x-30., x, raw, left=0., right=0.)
    fitted = calibration['model']['nominal_fov'][0, 2]
    take = np.abs(x) <= 240.
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2), layout='constrained')
    axes[0].plot(x[take], raw[take]/true.max(), color=BLUE, label='Reference LSF')
    axes[0].plot(x[take], true[take]/true.max(), color='k', ls=':', lw=2, label='Simulated truth')
    axes[0].plot(x[take], fitted[take]/true.max(), color=ORANGE, ls='--', label='Calibrated LSF')
    axes[0].set(xlabel='Along-scan offset [mas]', ylabel='Profile / true peak')
    axes[0].legend(fontsize=11)
    axes[1].axhline(0., color='0.7', lw=1)
    for value, color, label in [(raw, BLUE, 'Reference LSF'), (fitted, ORANGE, 'Calibrated LSF')]:
        axes[1].plot(x[take], 100*(value[take]-true[take])/true.max(), color=color, label=label)
    axes[1].set(xlabel='Along-scan offset [mas]', ylabel='Profile error / true peak [%]')
    export(fig, out, 'lsf_calibration',
        'SIMULATION. Field of view 1, effective wavenumber 1.48 per micrometre. Ten independent isolated stars calibrate the orange profile. The truth adds 2.5 percent of the reference profile displaced by +30 mas. The right panel enlarges the shape error. Training and target photons are disjoint. This fitted curve is not a real Gaia calibration.')
    summary = json.loads((work/'calibration_v2/summary.json').read_text())
    old, new = summary['heldout_reference'], summary['heldout_calibrated']
    fig, ax = plt.subplots(figsize=(6.4, 4.3), layout='constrained')
    ax.axhline(1., color='0.65', ls=':', lw=1)
    ax.plot([r['nu_eff'] for r in old], [r['chi2_per_dof'] for r in old], 'o-', color=BLUE, label='Reference LSF')
    ax.plot([r['nu_eff'] for r in new], [r['chi2_per_dof'] for r in new], 's--', color=ORANGE, label='Calibrated LSF')
    ax.set(xlabel=r'Effective wavenumber [$\mu$m$^{-1}$]', ylabel=r'Unused-star reduced $\chi^2$', ylim=(.97, 1.65))
    ax.legend(fontsize=11)
    export(fig, out, 'unused_stars',
        'Four isolated simulated stars were not used to fit the LSF. Each star still fits its own position, motion, parallax and window flux/background. The LSF stays fixed. Each has 1019 nominal residual degrees of freedom. Calibration uncertainty is not included in this diagnostic. The 1.54 per micrometre star retains excess residuals at 1.112. This is a predictive profile check, not an independent astrometric accuracy test.')


def host_plot(work, out):
    path = work/'lsf_target_v1/result.json.gz'
    if not path.exists():
        return
    result = read(path)['result']
    old = read(work.parent/'window_multi_host_20261103/campaign_v2/wrong_lsf_shape_result.json.gz')['search']
    groups = [old]+[m['result'] for m in result['members']]
    fig, (ax, period_ax) = plt.subplots(1, 2, figsize=(11.5, 4.5), layout='constrained')
    for i, search in enumerate(groups):
        if search is None or not search['ranking']:
            continue
        minimum = min(r['objective'] for r in search['ranking'])
        values = {r['host']:r['objective']-minimum for r in search['ranking']}
        marker = 'o' if i == 0 else ('s' if i == 1 else '.')
        color = BLUE if i == 0 else (ORANGE if i == 1 else '0.55')
        label = 'Reference LSF' if i == 0 else ('Calibrated mean' if i == 1 else ('Calibration probes' if i == 2 else None))
        x = np.arange(3)+(-.17 if i == 0 else (0. if i == 1 else .09+.055*(i-2)))
        ax.scatter(x, [values.get(f'star{j}', np.nan) for j in range(3)], marker=marker,
                   color=color, s=65 if i < 2 else 55, label=label, zorder=3)
    ax.set(xticks=range(3), xticklabels=['Star 0', 'Star 1\n(true binary)', 'Star 2'],
           ylabel=r'Host fit penalty, $\Delta Q$', xlim=(-.5, 2.5))
    ax.axhline(0, color='0.7', lw=1)
    ax.legend(fontsize=11, loc='upper left')
    period_ax.axhline(400., color='k', ls=':', label='Injected period')
    periods = [m['periods_days'].get('star1', np.nan) for m in result['members']]
    period_ax.scatter(range(len(periods)), periods, marker='s', color=ORANGE,
                      label='Blind search', s=45)
    alternatives = work/'lsf_start_v1/result.json.gz'
    if alternatives.exists():
        runs = [r for r in read(alternatives)['runs'] if r['host'] == 'star1']
        period_ax.scatter([r['member'] for r in runs], [r['period_days'] for r in runs],
                          color=GREEN, marker='o', s=45, label='Alternative fit')
    period_ax.set(xticks=range(4), xticklabels=['Mean', 'Draw 1', 'Draw 2', 'Draw 3'],
                  ylabel='Period fitted to star 1 [days]', ylim=(0, 450), xlim=(-.4, 3.4))
    period_ax.tick_params(axis='x', labelsize=11)
    period_ax.legend(fontsize=11)
    export(fig, out, 'host_after_calibration',
        'Exactly the retained wrong-LSF target photons and catalog. Each LSF has its own blind search for every host and a no-orbit model. Q is sample chi-square plus the independent catalog penalty. Smaller is better, and each profile has its own zero. Three predeclared Gaussian calibration draws retain full shape/origin covariance. Their scatter is sensitivity only. The calibrated searches favor the correct host but all find the wrong approximately 47 d period instead of 400 d. Alternative fits near 408 d start from previously fitted parameters, without injected values. Their objectives are 2.17 to 4.03 higher. Both period minima remain relevant, with no confidence or global-optimum claim. This targeted instrument-stress test does not validate a universal LSF.')


def recovery_plot(work, out):
    path = work/'fresh_v1/summary.json'
    if not path.exists():
        return
    rows = json.loads(path.read_text())['cases']
    rows = [r for r in rows if r['kind'] == 'matched']
    fig, ax = plt.subplots(figsize=(8., 4.8), layout='constrained')
    palette = dict(correct='#DDECE5', wrong='#F1D2CD', withheld='#EBE8DF', pending='white', resource_stopped='#ECECEC', exception='#ECECEC', worker_failed='#ECECEC', prepared='white')
    for row in rows:
        identity = row['identity']
        separation = int(identity.split('_')[1][1:])
        host = int(identity[-1])
        xi = [45, 110, 185].index(separation)
        state = row['host_outcome']
        ax.add_patch(plt.Rectangle((xi-.48, host-.46), .96, .92, facecolor=palette[state], edgecolor='white'))
        fit = row.get('best_host_fit')
        title = {'correct':'Correct host', 'wrong':'Wrong host', 'withheld':'Host withheld'}.get(state, state.replace('_', ' ').capitalize())
        detail = f"{fit['period_days']:.0f} d" if fit and row.get('chosen_host') is not None else ''
        ax.text(xi, host+.08 if detail else host, title, ha='center', va='center', fontsize=12)
        if detail:
            ax.text(xi, host-.18, detail, ha='center', va='center', fontsize=12)
    ax.set(xlim=(-.5, 2.5), ylim=(-.5, 2.5), xticks=range(3), xticklabels=['45', '110', '185'],
           yticks=range(3), yticklabels=['Star 0', 'Star 1', 'Star 2'],
           xlabel='Each neighbor distance from star 0 [mas]', ylabel='Injected binary host')
    ax.tick_params(which='both', length=0)
    export(fig, out, 'fresh_host_recovery',
        'Nine fresh simulated three-source scenes. Each cell is one noise realization, with 32 cached epochs and four independent CCDs. The true period is 430 d and true photocenter semimajor axis 1.5 mas. Neighbor flux ratios rotate among (0.15, 0.45), (0.45, 1.5), (1.5, 0.15) relative to star 0. Geometry and colors are fixed. Values are reported only where the host passes provisional checks. This is not a completeness map or host-error-rate measurement. Null, exact-overlap and wrong-LSF controls are separate.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', type=Path, required=True)
    args = parser.parse_args()
    out = args.work/'figures'
    out.mkdir(exist_ok=True)
    plt.style.use(ROOT/'sample_fit/validation.mplstyle')
    calibration_plots(args.work, out)
    host_plot(args.work, out)
    recovery_plot(args.work, out)


if __name__ == '__main__':
    main()
