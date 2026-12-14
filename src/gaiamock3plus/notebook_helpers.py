"""Input checks and small plots for the teaching notebooks.

Orbit models and likelihoods remain in gaiamock/gaiamock_tertiary. This module
does not calibrate real Gaia images or assign a detection threshold.

Main functions:
    input checks  load_data, table_to_data, checked_data, checked_prior,
                  filter_blended, window_samples, describe
    mock data     mock_data, mock_reference, mock_orbit_case,
                  inject_tertiary, main_sequence_mass
    results       native_fit, fit_table, model_scores, write_fit
    posteriors    posterior_model, cached_posterior, fingerprint, save_posterior, load_posterior,
                  posterior_status
    plots         style, finish, geometry, shift_demo, orbit_comparison,
                  residual_comparison, posterior_cloud, posterior_orbit_arcs
"""
from pathlib import Path
import hashlib
import json
import os

import numpy as np
from astropy.table import Table
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

from gaiamock3plus import gaiamock as gm
from gaiamock3plus import gaiamock_tertiary as gt

ROOT = Path(__file__).resolve().parent
ARRAY_KEYS = ('t_ast_yr', 'psi', 'plx_factor', 'ast_obs', 'ast_err')
DR4_COLUMNS = ('centroid_pos_al', 'centroid_pos_error_al', 'scan_pos_angle',
               'used_by_agis_al', 'obs_time_tcb', 'ccd_proc_flags',
               'obs_time_bary_corr', 'parallax_factor_al', 'transit_id',
               'ra0', 'dec0', 'g_mag')
REFERENCE_JD = 2457936.875
CASE_DEFAULTS = {
    'HD 114762': dict(source_id=3937211745905473024, ra=198.0792923,
        dec=17.5171238, parallax=25.2770860, g_mag=7.1519074,
        period=83.9179118, ecc=.3553158, a0=1.8802333,
        m_inner=1.31, a_outer_au=7.),
    'Gaia-4': dict(source_id=1457486023639239296, ra=209.5063269,
        dec=31.6954997, parallax=13.6239539, g_mag=11.9087772,
        period=578.5448939, ecc=.4177320, a0=.2510727,
        m_inner=.65, a_outer_au=7.),
    'Gaia BH3': dict(source_id=4318465066420528000, ra=294.8278492,
        dec=14.9309184, parallax=1.6728512, g_mag=11.2310877,
        period=4161.367077, ecc=.7273807, a0=26.9752275,
        m_inner=33.46, a_outer_au=70.),
}


def style():
    """Readable serif text, CM mathematics and GaiaMock's black/blue plots."""
    plt.rcParams.update({
        'font.family': 'serif', 'mathtext.fontset': 'cm', 'font.size': 13,
        'axes.labelsize': 16, 'axes.titlesize': 14, 'xtick.labelsize': 12,
        'ytick.labelsize': 12, 'legend.fontsize': 11, 'legend.frameon': False,
        'xtick.direction': 'in', 'ytick.direction': 'in', 'xtick.top': True,
        'ytick.right': True, 'xtick.minor.visible': True,
        'ytick.minor.visible': True, 'figure.dpi': 110,
    })


def finish(fig, name):
    """Show a figure; if GAIAMOCK_NOTEBOOK_FIGURES is set, also save it there as PNG and PDF."""
    folder = os.environ.get('GAIAMOCK_NOTEBOOK_FIGURES')
    if folder:
        out = Path(folder)
        out.mkdir(parents=True, exist_ok=True)
        fig.savefig(out / f'{name}.png', dpi=250, bbox_inches='tight')
        fig.savefig(out / f'{name}.pdf', bbox_inches='tight')
    plt.show()


def checked_data(data):
    """Reject malformed arrays rather than silently remove observations."""
    missing = [key for key in ARRAY_KEYS if key not in data]
    if missing:
        raise ValueError('Missing epoch arrays: ' + ', '.join(missing))
    result = dict(data)
    for key in ARRAY_KEYS:
        values = np.asarray(data[key], dtype=float)
        if values.ndim != 1 or not np.all(np.isfinite(values)):
            raise ValueError(f'{key} must be a finite one-dimensional array.')
        result[key] = values
    n = len(result['t_ast_yr'])
    if n == 0 or any(len(result[key]) != n for key in ARRAY_KEYS):
        raise ValueError('Epoch arrays must have the same nonzero length.')
    if np.any(result['ast_err'] <= 0):
        raise ValueError('Along-scan uncertainties must be positive, in mas.')
    for key in ('multipeak', 'blended'):
        values = np.asarray(result.get(key, np.zeros(n, bool)), dtype=bool)
        if values.shape != (n,):
            raise ValueError(f'{key} must contain one flag per observation.')
        result[key] = values
    result['binned'] = bool(result.get('binned', True))
    return result


def table_to_data(rows, source_id, binned=True):
    """Read one source in the tested DR4 pre-release epoch-table schema."""
    if source_id is None:
        raise ValueError('Set SOURCE_ID to the source you want to select.')
    if isinstance(source_id, (float, np.floating)):
        raise ValueError('Use an integer or string source_id to preserve all digits.')
    sid = int(source_id)
    if 'source_id' not in rows.colnames:
        raise ValueError('The table needs a source_id column for source selection.')
    if np.issubdtype(rows['source_id'].dtype, np.floating):
        raise ValueError('Floating-point source_id values may have lost precision.')
    chosen = rows[np.asarray(rows['source_id'], dtype=np.int64) == sid]
    if len(chosen) == 0:
        raise ValueError(f'Source {sid} is absent from this epoch-data table.')
    missing = [key for key in DR4_COLUMNS if key not in chosen.colnames]
    if missing:
        raise ValueError('Unsupported epoch-table schema. Missing: ' + ', '.join(missing))
    expected = {'centroid_pos_al': 'mas', 'centroid_pos_error_al': 'mas',
                'scan_pos_angle': 'deg', 'obs_time_tcb': 'ns',
                'obs_time_bary_corr': 'ns'}
    from astropy import units as u
    for key, unit in expected.items():
        actual = chosen[key].unit
        if actual is not None and u.Unit(actual) != u.Unit(unit):
            raise ValueError(f'{key} has unit {actual}; the reader expects {unit}. Convert explicitly.')
    data = checked_data(gt.epoch_astrometry_from_dr4(chosen, binned=binned))
    data['source_id'] = sid
    data['input_rows'] = len(chosen)
    return data


def load_data(mode, source_id=None, path=None, binned=True, arrays=None):
    """Load checked epoch data for one source.

    mode: 'prerelease' or 'local' (epoch table at path or $GAIA_DR4_PRERELEASE),
    'arrays' (dict or NPZ path), or 'dr4' (Gaia archive DataLink).
    No network call unless the user explicitly selects mode='dr4'.
    """
    if mode == 'arrays':
        if arrays is None:
            if path is None:
                raise ValueError('Supply epoch arrays or an NPZ path for arrays mode.')
            with np.load(Path(path).expanduser(), allow_pickle=False) as saved:
                arrays = {key: saved[key] for key in saved.files}
        return checked_data(arrays)
    if mode in ('prerelease', 'local'):
        filename = path or os.environ.get('GAIA_DR4_PRERELEASE')
        if not filename or not Path(filename).expanduser().is_file():
            raise FileNotFoundError(
                'Set DATA_PATH or GAIA_DR4_PRERELEASE to your epoch XML/FITS file, '
                'or select mock mode. No data were downloaded.')
        data = table_to_data(Table.read(Path(filename).expanduser()), source_id, binned)
        data['input_path'] = str(Path(filename).expanduser().resolve())
        return data
    if mode == 'dr4':
        if source_id is None:
            raise ValueError('Set SOURCE_ID before requesting DR4 DataLink data.')
        if isinstance(source_id, (float, np.floating)):
            raise ValueError('Use an integer or string source_id to preserve all digits.')
        try:
            rows = gt.fetch_epoch_astrometry_datalink(int(source_id))
        except Exception as error:
            raise RuntimeError(
                'DR4 DataLink retrieval failed. Public access and the final schema '
                'must be checked at release. Use a local epoch table or mock data.') from error
        return table_to_data(rows, source_id, binned)
    raise ValueError("Choose 'prerelease', 'local', 'arrays', or 'dr4'; generate mock data separately.")


def mock_data(system):
    """Epoch arrays of a gaiamock_tertiary.simulate_triple system, checked like real data."""
    arrays = dict(zip(ARRAY_KEYS, system['data']))
    arrays.update(binned=True, g_mag=system['truth']['G_inner'],
                  ra0=system['truth']['ra'], dec0=system['truth']['dec'],
                  input_kind='simulated triple')
    return checked_data(arrays)


def mock_reference(system):
    """True inner orbit of a simulate_triple system as a minimal fit-like dict for the comparison tables and plots."""
    truth = system['truth']
    orbit = dict(system['inner'], period=truth['P_in'], ecc=truth['e_in'],
                 a_rel_mas=truth['a0'])
    return {'theta': np.array([0., 0., truth['plx'], 0., 0., truth['P_in'], truth['e_in']]),
            'a0_mas': truth['a0'], 'known_mock_orbit': orbit}


def mock_orbit_case(name, c_funcs, seed=11):
    """A named source-inspired mock, not actual measurements of that star.

    P/e/a0/parallax/G defaults are approximate saved pre-release-fit values.
    The orientation, phase and proper motion are assumed for teaching.
    """
    cfg = CASE_DEFAULTS[name]
    np.random.seed(seed)
    arrays = gm.predict_astrometry_binary_in_terms_of_a0(
        cfg['ra'], cfg['dec'], cfg['parallax'], 3., -4., cfg['period'],
        .2 * cfg['period'], cfg['ecc'], .7, 1.1, .4, cfg['a0'],
        cfg['g_mag'], 'dr4', c_funcs)
    data = dict(zip(ARRAY_KEYS, arrays))
    data.update(g_mag=cfg['g_mag'], binned=True,
                source_id=cfg['source_id'], input_kind='source-inspired mock')
    return checked_data(data)


def filter_blended(data, drop=False):
    """Apply the displayed choice once, so fits and plots use identical rows."""
    data = checked_data(data)
    if not drop:
        return data
    keep = ~data['blended']
    n = len(keep)
    result = {}
    for key, value in data.items():
        if isinstance(value, np.ndarray) and value.shape == (n,):
            result[key] = value[keep]
        else:
            result[key] = value
    return checked_data(result)


def window_samples(data, override=None):
    """Number of along-scan window samples: override (12 or 18), else 12 for G > 16 and 18 otherwise."""
    if override is not None:
        if override not in (12, 18):
            raise ValueError('This 1D model supports 12 or 18 along-scan samples.')
        return override
    if 'g_mag' not in data or not np.isfinite(float(data['g_mag'])):
        raise ValueError('Set WINDOW_SAMPLES=12 or 18 when your arrays have no G magnitude.')
    return 12 if float(data['g_mag']) > 16 else 18


def describe(data):
    """Print a short summary of the epoch data: count, time span, median error and flags."""
    n = len(data['t_ast_yr'])
    print(f'{n} observations over {np.ptp(data["t_ast_yr"]):.2f} years')
    print('One value per transit' if data['binned'] else 'Individual CCD observations')
    print(f'Median reported along-scan error: {np.median(data["ast_err"]):.3f} mas')
    print(f'Multipeak flags: {data["multipeak"].sum()}, blended flags: {data["blended"].sum()}')
    if float(data.get('g_mag', 16)) < 13:
        print('Bright-source example: the centroid-shift table is a 1D approximation to real 2D windows.')


def checked_prior(prior):
    """Check a neighbor prior: dra, ddec (mas) and flux_ratio as (value, sigma); requires 0 < flux_ratio <= 1."""
    if prior is None or any(key not in prior for key in ('dra', 'ddec', 'flux_ratio')):
        raise ValueError('Supply neighbor priors for dra, ddec and flux_ratio. Real data do not inherit mock priors.')
    for key in ('dra', 'ddec', 'flux_ratio'):
        pair = prior[key]
        if not isinstance(pair, (tuple, list)) or len(pair) != 2 or not np.isfinite(pair[0]):
            raise ValueError(f'{key} needs (value, standard uncertainty).')
        sigma = pair[1]
        if sigma is not None and (np.isnan(sigma) or sigma <= 0):
            raise ValueError(f'{key} uncertainty must be positive, infinity, or None for a fixed value.')
    if not 0 < prior['flux_ratio'][0] <= 1:
        raise ValueError('This example expects a fainter neighbor: 0 < flux_ratio <= 1.')
    return dict(prior)


def native_fit(standard, data, c_funcs):
    """Convert the native cascade's attempted orbit to the plotted 12p form.

    standard: output of gaiamock.fit_full_astrometric_cascade. Returns a
    fit-like dict (theta, nonlinear, a0_mas, sigma_a0_mas, F2, chi2), or None
    if the cascade returned no orbit.
    """
    if len(standard) < 23 or standard[10] <= 0:
        return None
    period, phase, ecc = standard[10], standard[12], standard[14]
    args = [data[key] for key in ARRAY_KEYS]
    chi2, mu = gm.get_astrometric_chi2(*args, period, phase, ecc, c_funcs)
    theta = np.array([mu[0], mu[2], mu[4], mu[1], mu[3], period, ecc, phase,
                      mu[7], mu[5], mu[8], mu[6]])
    return {'theta': theta, 'nonlinear': np.array([period, phase, ecc]),
            'a0_mas': standard[17], 'sigma_a0_mas': standard[18],
            'F2': standard[21], 'chi2': chi2}


def fit_table(fit, key, fits, standard=None, reference=None):
    """Table of period, e, a0 and its error per fit; also prints the selected model and its BIC gain."""
    rows = []
    if reference is not None:
        rows.append(('Reference before injection', reference['theta'][5], reference['theta'][6],
                     reference['a0_mas'], reference.get('sigma_a0_mas', np.nan)))
    if standard is not None:
        rows.append(('GaiaMock orbit attempt', standard[10] if standard[10] > 0 else np.nan,
                     standard[14] if standard[10] > 0 else np.nan,
                     standard[17] if standard[10] > 0 else np.nan,
                     standard[18] if standard[10] > 0 else np.nan))
    rows.append(('With neighbor', fit['theta'][5], fit['theta'][6], fit['a0_mas'], fit['sigma_a0_mas']))
    table = Table(rows=rows, names=('Fit', 'Period [d]', 'e', 'a0 [mas]', 'sigma a0 [mas]'))
    for col in table.colnames[1:]:
        table[col].format = '.3f'
    print('Selected neighbor model:', gt.model_label(key))
    if '5par' in fits:
        null = fits['5par']
        null_bic = null['chi2'] + null['chi2_prior'] + null['n_par'] * np.log(len(null['residuals_mas']))
        gain = null_bic - fit['bic']
        print(f'BIC(no inner orbit) - BIC(selected orbit): {gain:.1f}')
    print('An orbit attempt and a model ranking alone do not establish a detection.')
    return table


def geometry(data):
    """Plot the scan axis (deg, modulo 180) against time and its histogram."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5), layout='constrained')
    angle = np.degrees(data['psi']) % 180
    axes[0].plot(data['t_ast_yr'], angle, 'k.', ms=4)
    axes[0].set(xlabel='Time from J2017.5 [yr]', ylabel='Scan axis [deg]', ylim=(0, 180))
    axes[1].hist(angle, bins=np.arange(0, 181, 15), histtype='step', color='k')
    axes[1].set(xlabel='Scan axis [deg]', ylabel='Observations', xlim=(0, 180))
    axes[1].yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
    return fig


def shift_demo(rho=200., flux=0.27, window=18):
    """Plot the projected separation and centroid shift (mas) against scan angle.

    One neighbor at separation rho (mas) with flux ratio flux. Static
    two-source geometry only; no inferred imaging resolution.
    """
    angles = np.linspace(0, 180, 361)
    s = rho * np.cos(np.radians(angles))
    bias = gt.centroid_bias(s, flux, window=window)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.7), layout='constrained')
    axes[0].plot(angles, s, color='0.3')
    axes[0].set(xlabel='Scan angle relative to neighbor [deg]', ylabel='Projected separation [mas]')
    axes[1].plot(angles, bias, color='b')
    axes[1].set(xlabel='Scan angle relative to neighbor [deg]', ylabel='Centroid shift [mas]')
    for ax in axes:
        ax.set_xlim(0, 180)
        ax.axhline(0, color='0.7', lw=.7)
    return fig


def model_scores(fits, selected, n_show=5):
    """Bar chart of Delta BIC for the n_show best models; the selected model is always shown, in blue."""
    available =[(key, result['bic']) for key, result in fits.items() if 'bic' in result]
    best = min(value for _, value in available)
    ordered = sorted(available, key=lambda pair: pair[1])
    displayed = ordered[:n_show]
    if selected not in [key for key, _ in displayed]:
        displayed[-1] = (selected, fits[selected]['bic'])
    labels = ['No inner orbit' if key == '5par' else gt.model_label(key) for key, _ in displayed]
    fig, ax = plt.subplots(figsize=(8, 3.8), layout='constrained')
    ax.barh(labels, [value - best for _, value in displayed],
            color=['b' if key == selected else '0.7' for key, _ in displayed])
    row = next(i for i, (key, _) in enumerate(displayed) if key == selected)
    ax.plot(fits[selected]['bic'] - best, row, 'bo', ms=5, zorder=3)
    ax.get_yticklabels()[row].set_color('b')
    ax.invert_yaxis()
    ax.set(xlabel=r'$\Delta$BIC from best tested model')
    if max(value - best for _, value in displayed) > 100:
        ax.set_xscale('symlog', linthresh=10)
    ax.set_xlim(left=-1.)
    return fig


def orbit_comparison(data, standard, fit, c_funcs, reference=None):
    """GaiaMock 2D orbit plots of the native fit and of the fit with the neighbor (data corrected for it)."""
    basic =native_fit(standard, data, c_funcs)
    panels = [('GaiaMock', basic, data['ast_obs']),
              ('With neighbor', fit, gt.corrected_data(fit, data['t_ast_yr'], data['psi'], data['plx_factor']))]
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.0), layout='constrained')
    for ax, (label, result, observations) in zip(axes, panels):
        if result is None:
            ax.text(.5, .5, 'No orbital model returned', ha='center', va='center', transform=ax.transAxes)
        else:
            th = result['theta']
            gm.plot_2d_orbit_and_residuals(data['t_ast_yr'], data['psi'], data['plx_factor'], observations,
                data['ast_err'], th[5], th[6], th[7] * th[5] / (2 * np.pi),
                th[0], th[1], th[2], th[3], th[4], *th[8:], 'dr4', c_funcs, ax=ax)
        if reference is not None:
            time = np.linspace(0, reference['theta'][5] / 365.25, 400)
            if 'known_mock_orbit' in reference:
                orbit = reference['known_mock_orbit']
                xy = gt.keplerian_relative_orbit(time,
                    *[orbit[key] for key in ('period', 'Tp', 'ecc', 'omega', 'inc', 'w', 'a_rel_mas')], c_funcs)
            else:
                xy = gt.photocenter_xy(reference, time, c_funcs)
            ax.plot(*xy, 'r--', lw=1.4)
        ax.set_title(label)
        ax.set_aspect('equal', adjustable='datalim')
        ax.set_xlabel(r'$\Delta\alpha\cos\delta$ [mas]', fontsize=16)
        ax.set_ylabel(r'$\Delta\delta$ [mas]', fontsize=16)
        ax.tick_params(labelsize=12)
    return fig


def residual_comparison(data, standard, fit, c_funcs):
    """Along-scan residuals (mas) against time for the native fit and the fit with the neighbor."""
    basic =native_fit(standard, data, c_funcs)
    t = data['t_ast_yr']
    err = data['ast_err']
    residuals = []
    if basic is not None:
        r = gm.get_astrometric_residuals_12par(*[data[k] for k in ARRAY_KEYS], basic['theta'], c_funcs) * err
        residuals.append(('GaiaMock orbit attempt', -r, 'k'))
    residuals.append(('With neighbor', fit['residuals_mas'], 'b'))
    fig, axes = plt.subplots(len(residuals), 1, figsize=(9, 2.4 * len(residuals)), sharex=True, layout='constrained', squeeze=False)
    for ax, (label, residual, color) in zip(axes[:, 0], residuals):
        ax.errorbar(t, residual, err, fmt='.', color=color, ms=4, lw=.8)
        ax.axhline(0, color='0.6', lw=.7)
        ax.set_title(label, fontsize=13)
        ax.set_ylabel('Residual [mas]')
    axes[-1, 0].set_xlabel('Time from J2017.5 [yr]')
    return fig


def fingerprint(data, prior, options):
    """SHA-256 of the data, flags, prior, options, model code and bias table; marks which inputs a saved result used."""
    h =hashlib.sha256()
    for key in ARRAY_KEYS + ('multipeak', 'blended'):
        h.update(np.ascontiguousarray(data[key]).tobytes())
    h.update(json.dumps({'binned': bool(data.get('binned', True))}, sort_keys=True).encode())
    h.update(json.dumps({'prior': prior, 'options': options}, sort_keys=True, default=lambda x: np.asarray(x).tolist()).encode())
    h.update((ROOT / 'gaiamock_tertiary.py').read_bytes())
    h.update((ROOT / 'gaiamock.py').read_bytes())
    h.update((ROOT / 'kepler_solve_astrometry.c').read_bytes())
    h.update((ROOT / 'data/tertiary_centroid_bias.npz').read_bytes())
    return h.hexdigest()


def save_posterior(path, posterior, stamp):
    """Save at most 5000 draws (a fixed random subset) and the metadata to an NPZ file with the fingerprint stamp."""
    path =Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {}
    metadata = {}
    size = len(posterior['period'])
    keep = np.random.default_rng(714).choice(size, min(size, 5000), replace=False)
    for key, value in posterior.items():
        if isinstance(value, np.ndarray):
            arrays[key] = value[keep] if value.shape[0] == size else value
        else:
            metadata[key] = value
    metadata.update(full_retained_draws=size, saved_draws=len(keep),
                    cache_schema_version=2,
                    cache_scope='reproducible subset of mode-local joint posterior; convergence summary from full chain')
    arrays['metadata_json'] = np.array(json.dumps(metadata, default=lambda x: np.asarray(x).tolist()))
    arrays['fingerprint'] = np.array(stamp)
    np.savez_compressed(path, **arrays)


def load_posterior(path, stamp):
    """Load a saved posterior; None if the file is missing or its fingerprint differs from stamp."""
    path =Path(path)
    if not path.is_file():
        return None
    with np.load(path, allow_pickle=False) as saved:
        if str(saved['fingerprint']) != stamp:
            return None
        result = json.loads(str(saved['metadata_json']))
        for key in saved.files:
            if key not in ('metadata_json', 'fingerprint'):
                result[key] = saved[key]
    return result


def posterior_cloud(posterior, reference=None):
    """Plot inner period against eccentricity and eccentricity against a0 (mas) for the posterior draws."""
    n =len(posterior['period'])
    rng = np.random.default_rng(29)
    keep = rng.choice(n, size=min(n, 18000), replace=False)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), layout='constrained')
    axes[0].plot(posterior['period'][keep], posterior['ecc'][keep], 'k.', ms=.6, rasterized=True)
    axes[0].set(xlabel='Inner period [d]', ylabel='Inner eccentricity', ylim=(0, 1))
    axes[0].xaxis.set_major_locator(MaxNLocator(nbins=4))
    axes[1].plot(posterior['ecc'][keep], posterior['a0'][keep], 'k.', ms=.6, rasterized=True)
    axes[1].set(xlabel='Inner eccentricity', ylabel=r'$a_0$ [mas]', xlim=(0, 1))
    if reference is not None:
        axes[0].plot(reference['theta'][5], reference['theta'][6], 'r*', ms=11)
        axes[1].plot(reference['theta'][6], reference['a0_mas'], 'r*', ms=11)
    ecc = np.asarray(posterior['ecc'])
    good = ecc[np.isfinite(ecc)]
    lo, hi = good.min(), good.max()
    if reference is not None:
        lo, hi = min(lo, reference['theta'][6]), max(hi, reference['theta'][6])
    pad = max(.005, .12 * (hi - lo))
    axes[0].set_ylim(max(0., lo - pad), min(1., hi + pad))
    axes[1].set_xlim(max(0., lo - pad), min(1., hi + pad))
    return fig


def posterior_status(posterior):
    """Print the chain-length check (retained length / autocorrelation time, aim for >= 50) and its limits."""
    span =float(posterior['n_per_tau'])
    print(f'Retained chain length / estimated autocorrelation time: {span:.1f}')
    if 'sampler_steps' in posterior:
        print(f"Saved run: {posterior['sampler_steps']} steps, {posterior['burn_steps']} burn-in steps.")
    if 'saved_draws' in posterior:
        print(f"Stored {posterior['saved_draws']} representative draws from {posterior['full_retained_draws']} retained draws.")
    print('Mode-local posterior. This chain alone does not rule out distant period aliases.')
    if not np.isfinite(span) or span < 50:
        print('Exploratory chain: extend sampling and recheck convergence before reporting final intervals.')
    else:
        print('The length check passes. Also inspect traces, alternative starts and model dependence.')


def posterior_model(key, prior):
    """Sampler settings for a cascade model key: (motion, bary_acc, prior); a background-star model frees the parallax difference."""
    motion, acceleration = key.split('/')
    sampled_prior = dict(prior)
    if motion.startswith('background '):
        motion = motion.removeprefix('background ')
        sampled_prior.setdefault('dplx', (0.0, np.inf))
    return motion, {'False': False, 'True': True, 'jerk': 'jerk'}[acceleration], sampled_prior


def cached_posterior(data, prior, fit, c_funcs, options, cache_extra, cache_path, run=False, n_steps=10000, burn=1000):
    """Joint posterior of a fitted model: sample it (run=True) or load a saved one whose fingerprint matches.

    options are passed to gaiamock_tertiary.sample_tertiary_posterior. The fingerprint covers the data, prior, options, cache_extra,
    the fit's starting point and the model code. Saved files are never overwritten. Returns the posterior dict or None.
    """
    if fit is None or options.get('motion') == 'no tertiary':
        print('No neighbor model to sample. Inspect the model comparison first.')
        return None
    cache_options = {**cache_extra, 'mode_start': np.round(fit['nonlinear'], 3), **options}
    stamp = fingerprint(data, prior, cache_options)
    if run:
        arrays = [data[name] for name in ARRAY_KEYS]
        posterior = gt.sample_tertiary_posterior(*arrays, c_funcs, prior, fit, n_steps=n_steps, burn=burn, **options)
        print('Posterior sampled for the current data. The saved example was not overwritten.')
    else:
        posterior = load_posterior(cache_path, stamp)
        if posterior is None:
            print('No matching saved posterior. Set RUN_POSTERIOR=True to sample these data.')
            return None
        print('Loaded a matching saved posterior.')
    posterior_status(posterior)
    return posterior


def write_fit(path, data, fit, selected, prior, settings):
    """Write an inspectable result once; never overwrite an existing export."""
    path = Path(path).expanduser()
    if path.exists():
        raise FileExistsError('Choose a new output name to preserve the existing fit.')
    record = {'source_id': data.get('source_id'), 'reference_jd_tcb': REFERENCE_JD,
              'input_path': data.get('input_path'),
              'input_model_fingerprint': fingerprint(data, prior, settings),
              'n_observations': len(data['t_ast_yr']), 'binned': data['binned'],
              'selected_model': selected, 'period_day': float(fit['theta'][5]),
              'ecc': float(fit['theta'][6]), 'a0_mas': float(fit['a0_mas']),
              'sigma_a0_mas': float(fit['sigma_a0_mas']), 'F2': float(fit['F2']),
              'prior': prior, 'settings': settings, 'scope': 'fit and model comparison, not a validated companion detection'}
    path.parent.mkdir(parents=True, exist_ok=True)
    def serializable(value):
        if isinstance(value, dict):
            return {key: serializable(item) for key, item in value.items()}
        if isinstance(value, (list, tuple, np.ndarray)):
            return [serializable(item) for item in value]
        if isinstance(value, (float, np.floating)) and not np.isfinite(value):
            return 'inf' if value > 0 else '-inf' if value < 0 else None
        if isinstance(value, np.generic):
            return value.item()
        return value
    path.write_text(json.dumps(serializable(record), indent=2, allow_nan=False))


def main_sequence_mass(absolute_g):
    """Main-sequence mass (Msun, 0.08-5 grid) whose absolute G magnitude is closest to absolute_g."""
    masses =np.geomspace(.08, 5., 4000)
    magnitudes = gt.main_sequence_MG(masses)
    good = np.isfinite(magnitudes)
    if not np.isfinite(absolute_g) or not magnitudes[good].min() <= absolute_g <= magnitudes[good].max():
        raise ValueError('The assumed main-sequence magnitude lies outside the mass table.')
    return float(masses[np.argmin(np.abs(magnitudes - absolute_g))])


def inject_tertiary(data, reference, m_inner, a_outer_au, delta_g, c_funcs, seed=3, window=None):
    """Conditional MS-tertiary injection using the selected window response.

    Adds a main-sequence tertiary delta_g (mag) fainter than the source, on an
    outer orbit of a_outer_au (au) around m_inner (Msun), to the data of a
    reference fit. Transits with |s| > 250 mas become multipeak, with no shift.
    Returns (data, truth, outer orbit, prior, m3).
    """
    window = window_samples(data, window)
    if not np.isfinite(m_inner) or m_inner <= 0 or not np.isfinite(a_outer_au) or a_outer_au <= 0:
        raise ValueError('Inner mass and outer semimajor axis must be finite and positive.')
    if not np.isfinite(delta_g) or delta_g < 0:
        raise ValueError('The table-based example expects a fainter neighbor: DELTA_G >= 0.')
    parallax = float(reference['theta'][2])
    if parallax <= 0:
        raise ValueError('This bound-orbit injection needs a positive reference parallax.')
    absolute_g = float(data['g_mag']) + 5 * np.log10(parallax / 100)
    m3 = main_sequence_mass(absolute_g + delta_g)
    flux = 10 ** (-.4 * delta_g)
    period = np.sqrt(a_outer_au ** 3 / (m_inner + m3)) * 365.25
    inner_a = (m_inner * (reference['theta'][5] / 365.25) ** 2) ** (1 / 3)
    eccentricity = .2
    q = m3 / m_inner
    stability_limit = 2.8 * (1 + q) ** .4 * (1 + eccentricity) ** .4 / (1 - eccentricity) ** .2
    if a_outer_au * (1 - eccentricity) / inner_a <= stability_limit:
        raise ValueError('This example fails the stated Mardling–Aarseth coplanar stability screen. Increase A_OUTER_AU.')
    outer = dict(period=period, Tp=.3 * period, ecc=eccentricity, omega=1.2,
                 inc=.9, w=2., a_rel_mas=a_outer_au * parallax,
                 mass_fraction=m3 / (m_inner + m3))
    observations, truth = gt.add_tertiary_to_epoch_astrometry(
        *[data[key] for key in ARRAY_KEYS[:4]], {'flux_ratio': flux, 'orbit': outer},
        c_funcs, photocenter_xy=gt.photocenter_xy(reference, data['t_ast_yr'], c_funcs), window=window)
    multipeak = np.abs(truth['s']) > 250
    observations -= np.where(multipeak, truth['bias'], 0.)
    injected = dict(data)
    injected.update(ast_obs=observations, multipeak=multipeak)
    rng = np.random.default_rng(seed)
    x0, y0 = gt.keplerian_relative_orbit(np.array([0.]), outer['period'], outer['Tp'],
        outer['ecc'], outer['omega'], outer['inc'], outer['w'], outer['a_rel_mas'], c_funcs)
    x0, y0 = float(x0[0]), float(y0[0])
    prior = dict(dra=(x0 + 5 * rng.normal(), 5.), ddec=(y0 + 5 * rng.normal(), 5.),
                 flux_ratio=(flux * (1 + .2 * rng.normal()), .2 * flux))
    prior.update(gt.keplerian_prior(np.hypot(x0, y0), parallax, m_inner + m3, m3))
    return checked_data(injected), truth, outer, prior, m3


def posterior_orbit_arcs(posterior, t, c_funcs, reference, outer):
    """Inner full-cycle curves and outer curves restricted to observed times."""
    keep = np.random.default_rng(43).choice(len(posterior['period']),
        min(40, len(posterior['period'])), replace=False)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.5), layout='constrained')
    times = np.linspace(np.min(t), np.max(t), 200)
    for i in keep:
        period = posterior['period'][i]
        inner_times = np.linspace(0, period / 365.25, 300)
        A, B, F, G = posterior['thiele_innes'][i]
        phase = posterior['samples'][i, 1]
        xy = gm.photocenter_orbit_2d_from_thiele_innes(inner_times, 1.,
            period, posterior['ecc'][i], phase * period / (2 * np.pi),
            A, B, F, G, c_funcs)
        axes[0].plot(*xy, color='b', alpha=.18, lw=.8)
        parameters = dict(posterior['tertiary_fixed'])
        parameters.update(dict(zip(posterior['names'][3:], posterior['samples'][i, 3:])))
        xy = gt.keplerian_propagate(times, parameters['dra'], parameters['ddec'],
            parameters['z_rel'], parameters['pmra_rel'], parameters['pmdec_rel'],
            parameters['vz_rel'], 10 ** parameters['log10_gm'])
        axes[1].plot(*xy, color='b', alpha=.18, lw=.8)
    axes[0].plot(*gt.photocenter_xy(reference,
        np.linspace(0, reference['theta'][5] / 365.25, 300), c_funcs), 'r--', lw=1.6)
    xy = gt.keplerian_relative_orbit(times, outer['period'], outer['Tp'], outer['ecc'],
        outer['omega'], outer['inc'], outer['w'], outer['a_rel_mas'], c_funcs)
    axes[1].plot(*xy, 'r--', lw=1.6)
    for ax, title in zip(axes, ['Inner orbit', 'Outer path during the observations']):
        ax.set_title(title, fontsize=13)
        ax.invert_xaxis()
        ax.set_aspect('equal', adjustable='datalim')
        ax.set_xlabel(r'$\Delta\alpha\cos\delta$ [mas]')
        ax.set_ylabel(r'$\Delta\delta$ [mas]')
    return fig
