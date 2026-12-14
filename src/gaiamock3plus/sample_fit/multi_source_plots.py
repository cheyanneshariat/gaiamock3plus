"""Small displays of retained multi-source fits. No optimization or host choice."""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

COLORS = ['#2166ac', '#d07819', '#308565', '#8856a7', '#b2182b']
STYLE = Path(__file__).with_name('validation.mplstyle')


def native_host_parameters(fit):
    """Export 12 GaiaMock parameter VALUES for the fitted host, without errors.

    The scene's first five parameters describe source0. The chosen host may
    have different linear astrometry. Add that source's relative terms before
    using GaiaMock's native orbit interface. No covariance is exported here.
    """
    h = fit.get('host_index')
    if h is None or not 0 <= h < len(fit['source_ids']):
        raise ValueError('a fit with an identified candidate orbital host is required')
    p = np.asarray(fit['p'], float)
    result = p[:12].copy()
    if h:
        offset = 12+6*(h-1)
        relative = p[offset:offset+6]
        result[:5] += relative[[0, 1, 4, 2, 3]]
    return result


def best_numerical_fit(search):
    """Return a diagnostic minimum even if host reporting is withheld."""
    fits = [h['fit'] for h in search['hosts'] if h.get('fit') is not None and h['fit']['success']]
    if not fits:
        raise ValueError('no successful candidate-host fit is available')
    return min(fits, key=lambda f: f['objective'])


def host_comparison(search, truth_host=None, catalog=None):
    records = search['hosts']
    fits = [r.get('fit') for r in records]
    objectives = np.array([f['objective'] if f is not None and f['success'] else np.nan for f in fits])
    if not np.any(np.isfinite(objectives)):
        raise ValueError('no finite fitted host objective')
    delta = objectives-np.nanmin(objectives)
    scale = max(12., 1.25*np.nanmax(delta))
    with plt.style.context(STYLE):
        if catalog is None:
            fig, ax = plt.subplots(figsize=(7.4, 4.6), layout='constrained')
        else:
            fig, (sky, ax) = plt.subplots(1, 2, figsize=(11.5, 4.8), layout='constrained')
            positions = np.vstack([np.zeros(2), np.asarray(catalog['mean'])[:, :2]])
            fluxes = np.r_[1., 10**np.asarray(catalog['mean'])[:, 5]]
            for i, (label, position, flux) in enumerate(zip(catalog['source_ids'], positions, fluxes)):
                sky.scatter(*position, s=80+120*flux, color=COLORS[i % len(COLORS)])
                sky.annotate(label, position, xytext=(8, 8), textcoords='offset points', fontsize=12)
                if label == truth_host:
                    sky.scatter(*position, s=320, facecolor='none', edgecolor='#b2182b', linewidth=1.6)
            sky.set(xlabel=r'Relative $\alpha\cos\delta$ [mas]', ylabel=r'Relative $\delta$ [mas]')
            sky.margins(.3)
            sky.set_aspect('equal', adjustable='box')
        for i, (record, fit, value) in enumerate(zip(records, fits, delta)):
            if not np.isfinite(value):
                ax.plot(i, .8*scale, marker='x', ms=8, color='0.5')
                continue
            color = COLORS[i % len(COLORS)]
            ax.vlines(i, 0, value, color=color, lw=2)
            ax.plot(i, value, 'o', color=color, ms=8)
            ax.text(i, value+.045*scale, f"{fit['p'][5]:.1f} days", ha='center', fontsize=12)
            if record['host'] == truth_host:
                ax.plot(i, value, 'o', ms=16, mfc='none', mec='#b2182b', mew=1.5,
                        label='Injected binary host')
        ax.set_xticks(range(len(records)), [r['host'] for r in records])
        ax.set(xlim=(-.5, len(records)-.5), ylim=(-.06*scale, scale),
               xlabel='Star allowed to have the orbit',
               ylabel='Extra fit penalty\n(lower is better)')
        if truth_host is not None:
            ax.legend(loc='upper right', fontsize=11)
    return fig


def component_window(search, data, epoch=None, ccd=0):
    fit = best_numerical_fit(search)
    components = np.asarray(fit['component_counts'])
    positions = np.asarray(fit['positions'])
    if epoch is None:
        separations = np.abs(positions[:, None, :]-positions[None, :, :])
        for i in range(len(positions)):
            separations[i, i] = np.inf
        epoch = int(np.argmax(np.min(separations, axis=(0, 1))))
    x = np.asarray(data['x'])[epoch, ccd]
    x = x-np.mean(x)
    counts, noise = [np.asarray(data[k])[epoch, ccd] for k in ['counts', 'sigma']]
    model = np.asarray(fit['model_counts'])[epoch, ccd]
    with plt.style.context(STYLE):
        fig, axes = plt.subplots(2, 1, figsize=(8, 5.3), sharex=True,
            height_ratios=(3, 1.1), layout='constrained')
        axes[0].step(x, model/1000, where='mid', color='black', lw=1.7, label='All stars + background')
        for i, label in enumerate(fit['source_ids']):
            axes[0].step(x, components[i, epoch, ccd]/1000, where='mid', lw=1.5,
                         color=COLORS[i % len(COLORS)], ls=['-', '--', ':', '-.'][i % 4], label=label)
        axes[0].errorbar(x, counts/1000, noise/1000, color='black', fmt='o', ms=4,
                        lw=1, label='Simulated samples')
        axes[0].set_ylabel('Counts per sample\n[thousands]')
        axes[0].legend(loc='upper right', fontsize=10)
        axes[1].axhline(0, color='0.6', lw=1)
        axes[1].errorbar(x, (counts-model)/noise, np.ones_like(noise), fmt='o', color='black', ms=4, lw=1)
        axes[1].set(xlabel='Position along the window [mas]', ylabel='Difference\n/ noise')
        axes[1].yaxis.label.set_size(13)
    return fig, dict(epoch_index=epoch, ccd_index=ccd,
                    candidate_host=fit['host'], host_reporting_status=search['status'])
