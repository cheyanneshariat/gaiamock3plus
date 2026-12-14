"""Plain plots of retained calibration-aware period assessments. No fitting."""
import gzip
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator


def load_case(directory, case_id):
    directory = Path(directory)
    with gzip.open(directory/(case_id+'_period.json.gz'), 'rt') as stream:
        result = json.load(stream)
    rows = [json.loads(line) for line in (directory/'search_results.jsonl').read_text().splitlines()]
    matches = [row for row in rows if row['case']['realization_id'] == case_id]
    if len(matches) != 1:
        raise ValueError('the retained scene identity must occur exactly once')
    return result, matches[0]


def plot_assessment(result, *, original_sigma=None, truth_period=None):
    """Return a figure from the stored numerical profile, without refitting.

    The old band uses its explicitly supplied local sigma. The new curve uses
    jointly profiled independent calibration. Neither is a posterior density.
    A failed grid value leaves a visible gap. No support is bridged across it.
    """
    grid = np.asarray(result.get('grid_days', []), float)
    delta = np.asarray(result.get('delta_objective', []), float)
    if grid.ndim != 1 or len(grid) < 2 or grid.shape != delta.shape:
        raise ValueError('this assessment has no numerical profile to plot')
    if not np.any(np.isfinite(delta)):
        raise ValueError('no converged period-grid point is available for a profile plot')
    report = result.get('reporting', {})
    support = report.get('supported_ranges', result.get('support', {})).get('3.84', [])
    closed = len(support) == 1 and not support[0]['lower_open'] and not support[0]['upper_open']
    with plt.style.context(Path(__file__).with_name('validation.mplstyle')):
        fig, axes = plt.subplots(1, 2 if closed else 1,
            figsize=(10.5, 4.6) if closed else (7.5, 4.8), squeeze=False, layout='constrained')
        for ax in axes[0]:
            ax.plot(grid, delta, 'ko-', lw=1, ms=4)
            if np.any(~np.isfinite(delta)):
                ax.plot(grid[~np.isfinite(delta)], np.full(np.sum(~np.isfinite(delta)), .97),
                        'x', color='0.5', ms=6, transform=ax.get_xaxis_transform())
            ax.axhline(1., color='0.55', ls=':', lw=1)
            ax.axhline(3.84, color='0.55', ls='--', lw=1)
            if truth_period is not None:
                ax.axvline(truth_period, color='#b2182b', ls='--', lw=1.4)
            if original_sigma is not None and np.isfinite(original_sigma) and original_sigma > 0:
                center = result['original_period_days']
                ax.axvspan(max(grid.min(), center-1.96*original_sigma),
                           min(grid.max(), center+1.96*original_sigma), color='0.86', zorder=-1)
            ax.set_xlabel('Inner period [days]')
            ax.set_ylabel(r'$\Delta$ penalized $\chi^2$')
        axes[0, 0].set_xscale('log')
        axes[0, 0].set_xlim(grid.min(), grid.max())
        axes[0, 0].set_yscale('symlog', linthresh=1.)
        finite = delta[np.isfinite(delta)]
        axes[0, 0].set_ylim(-.03, max(5., 1.2*finite.max()))
        if closed:
            lo, hi = support[0]['lower_days'], support[0]['upper_days']
            pad = .4*(hi-lo)
            axes[0, 1].set(xlim=(max(grid.min(), lo-pad), min(grid.max(), hi+pad)), ylim=(-.1, 8.))
            axes[0, 1].xaxis.set_major_locator(MaxNLocator(5))
        handles = [Line2D([], [], color='black', marker='o', lw=1, ms=4, label='Calibration-aware profile')]
        if original_sigma is not None:
            handles.append(Patch(color='0.86', label=r'Original local $1.96\sigma$'))
        if truth_period is not None:
            handles.append(Line2D([], [], color='#b2182b', ls='--', label='Injected period'))
        if np.any(~np.isfinite(delta)):
            handles.append(Line2D([], [], color='0.5', marker='x', ls='none', label='Unconverged trial'))
        axes[0, 0].legend(handles=handles, loc='lower left', fontsize=9,
                          frameon=True, facecolor='white', edgecolor='white', framealpha=1.)
    return fig
