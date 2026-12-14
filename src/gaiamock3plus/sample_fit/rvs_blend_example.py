"""Bounded, synthetic RVS blend demonstration using known window geometry.

Run from any directory with the existing environment, no network access:
OMP_NUM_THREADS=1 python sample_fit/rvs_blend_example.py --out NEW_DIRECTORY
RVs are constant, chosen inputs. They are not linked to an orbital solution.
"""
import argparse
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import sys
import time

for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
            'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from gaiamock3plus import gaiamock as gm
from gaiamock3plus import gaiamock_samples as gs
from gaiamock3plus.sample_fit.rvs_blend import (analytic_template, composite_spectrum,
    fit_single_velocity, fit_two_velocities, C_KMS, AL_RV_KMS_PER_MAS)


def run(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    # Read local precomputed GOST scans, then select twelve spanning scan angle.
    table = gm.get_gost_one_position(150., 20., 'dr4')
    psi, pf, jd = gm.fetch_table_element(['scanAngle[rad]', 'parallaxFactorAlongScan',
        'ObservationTimeAtBarycentre[BarycentricJulianDateInTCB]'], table)
    take = np.argsort(psi)[np.linspace(0, len(psi) - 1, 12).astype(int)]
    psi, pf = np.asarray(psi)[take], np.asarray(pf)[take]
    t = np.asarray(gm.rescale_times_astrometry(np.asarray(jd)[take], 'dr4'))
    # Explicit synthetic geometry. No fitted quantity is treated as truth.
    # The point host is the wavelength reference, eta_host=0 at every scan.
    inner_x, inner_y = np.zeros(len(t)), np.zeros(len(t))
    wave = 846. + .025 * np.arange(961)
    primary = analytic_template()
    cases = (
        dict(name='faint_wd', label='Featureless WD light', template='featureless_wd', f_rvs=.02,
             rv=(12., 12.), pm=(0., 0.), dplx=0.),
        dict(name='line_rich_same_rv', label='Line-rich neighbor, same RV', template='line_rich', f_rvs=.4,
             rv=(12., 12.), pm=(0., 0.), dplx=0.),
        dict(name='field_different_rv', label='Field neighbor, different RV', template='line_rich', f_rvs=.3,
             rv=(12., 48.), pm=(7., -4.), dplx=-2.),
    )
    arrays, records = dict(wavelength_vacuum_nm=wave, t_year=t, psi_rad=psi, parallax_factor_al=pf), []
    for case_number, case in enumerate(cases):
        nb = dict(dra=120., ddec=80., flux_ratio=.2, pmra_rel=case['pm'][0],
                  pmdec_rel=case['pm'][1], dplx=case['dplx'])
        scene = gs.simulate_windows(t, psi, pf, (0., 0., 5., 3., -4.),
            (inner_x, inner_y), nb, 15., np.random.default_rng(113 + case_number),
            colours=(1.48, 1.36), lsf_truth=dict(gaia_edr3=True))
        # Independent explicit AL difference agrees with the window definition.
        eta = ((nb['dra'] + nb['pmra_rel'] * t - inner_x) * np.sin(psi)
               + (nb['ddec'] + nb['pmdec_rel'] * t - inner_y) * np.cos(psi)
               + nb['dplx'] * pf)
        offsets = np.column_stack((np.zeros(len(eta)), eta))
        pair = (primary, analytic_template(case['template']))
        model = composite_spectrum(wave, pair, case['rv'], offsets, case['f_rvs'])
        # Assumed normalized-flux noise, not a Gaia magnitude/SNR calibration.
        sigma = np.full_like(model, .01)
        flux = model + np.random.default_rng(801 + case_number).normal(size=model.shape) * sigma
        single = fit_single_velocity(wave, flux, sigma, primary)
        double = fit_two_velocities(wave, flux, sigma, pair, offsets, case['f_rvs'])
        records.append(dict(**case, g_flux_ratio=.2, geometry=nb, single=single, double=double,
            templates=[asdict(template) for template in pair],
            window_seed=113 + case_number, spectral_noise_seed=801 + case_number,
            window_counts_sha256=hashlib.sha256(scene['counts'].tobytes()).hexdigest()))
        for key, val in dict(al_offset_mas=eta, model=model, flux=flux, sigma=sigma).items():
            arrays[case['name'] + '_' + key] = val
    metadata = dict(status='synthetic_demonstration', resolving_power=11500.,
        geometric_kms_per_mas=AL_RV_KMS_PER_MAS, geometric_law='DR3 approximation; DR4 transfer unverified',
        wavelength_medium='vacuum; approximate synthetic line centers, not atomic calibrators',
        noise='independent Gaussian normalized-flux sigma=0.01, assumed; no RVS magnitude calibration',
        throughput='unit throughput for both components and all scans; no RVS window/AC-loss model',
        geometry='known point-host window simulation; host-centered perfect wavelength reference; no geometry uncertainty',
        velocities='chosen constant true RV pair across scans; same-RV cases isolate geometric shifts; no orbital RV inference',
        template_scope='analytic synthetic Ca-triplet-like profiles; featureless WD is an optimistic limiting case',
        fit_scope='fixed template/continuum ratio/throughput/geometry, finite multistart; local conditional errors only',
        primary_source='https://doi.org/10.1051/0004-6361/202245353',
        code_sha256={path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in
                     (Path(__file__), Path(__file__).with_name('rvs_blend.py'))},
        cases=records, elapsed_seconds=time.perf_counter() - start)
    (out / 'summary.json').write_text(json.dumps(metadata, indent=2) + '\n')
    np.savez_compressed(out / 'spectra.npz', **arrays)
    plot(out, arrays, records)
    print(json.dumps(dict(output=str(out.resolve()), elapsed_seconds=metadata['elapsed_seconds'],
        cases=[dict(name=r['name'], status=r['double']['status'], rv_kms=r['double']['rv_kms']) for r in records]), indent=2))


def plot(out, arrays, records):
    style = {'font.family': 'serif', 'font.serif': ['DejaVu Serif'], 'mathtext.fontset': 'cm',
        'font.size': 11, 'axes.labelsize': 13, 'legend.fontsize': 9, 'legend.frameon': False,
        'xtick.direction': 'in', 'ytick.direction': 'in', 'xtick.top': True, 'ytick.right': True,
        'pdf.fonttype': 42, 'savefig.dpi': 230}
    with plt.rc_context(style):
        fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), sharey=True, layout='constrained')
        velocity = C_KMS * np.log(arrays['wavelength_vacuum_nm'] / 854.44)
        for ax, record in zip(axes, records):
            name = record['name']
            eta = arrays[name + '_al_offset_mas']
            for i, color in ((int(np.argmin(eta)), '#2166ac'), (int(np.argmax(eta)), '#d95f02')):
                ax.plot(velocity, arrays[name + '_model'][i], color=color,
                        label=rf'$\Delta\eta={eta[i]:.0f}$ mas')
            ax.set(xlim=(-100, 120), ylim=(.58, 1.025), title=record['label'],
                   xlabel=r'Velocity offset [km s$^{-1}$]')
            ax.legend(loc='lower left')
        axes[0].set_ylabel('Continuum-normalized flux')
        for ext in ('png', 'pdf'):
            fig.savefig(out / ('line_profiles.' + ext))
        plt.close(fig)
        fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), sharey=True, layout='constrained')
        for ax, record in zip(axes, records):
            name = record['name']
            x = arrays[name + '_al_offset_mas']
            rows = record['single']
            rv = np.array([np.nan if r['rv_kms'] is None else r['rv_kms'] for r in rows])
            err = np.array([np.nan if r['sigma_kms'] is None else r['sigma_kms'] for r in rows])
            ax.errorbar(x, rv, yerr=err, fmt='o', ms=4, color='#2166ac', label='Single-template apparent RV')
            ax.axhline(record['rv'][0], color='#b2182b', lw=1.3, label='True host RV')
            double = record['double']
            if double['status'] == 'ok':
                v = double['rv_kms'][0]
                s = np.sqrt(double['covariance_kms2'][0][0])
                ax.axhspan(v - s, v + s, color='#4d9221', alpha=.22)
                ax.axhline(v, color='#4d9221', label='Joint two-spectrum host RV')
            ax.set(title=record['label'], xlabel=r'Neighbor AL offset $\Delta\eta$ [mas]')
        axes[0].set_ylabel(r'Host RV [km s$^{-1}$]')
        axes[1].legend(loc='best')
        for ext in ('png', 'pdf'):
            fig.savefig(out / ('apparent_rv.' + ext))
        plt.close(fig)
    (out / 'caption.txt').write_text(
        'Synthetic Ca-triplet-like spectra at R=11500. The two profile colors show the smallest and largest known AL offsets. '
        'The line-profile velocity axis is c ln(lambda / 854.44 nm), using the synthetic vacuum line center. '
        'The DR3 displacement approximation is -0.146 km/s per mas; its DR4 calibration remains unverified. '
        'Same-RV examples have true RV=(12,12) km/s; the field example has (12,48) km/s. '
        'RVS continuum ratios are 0.02, 0.4, 0.3, independently chosen from the common G-band ratio 0.2. '
        'Both spectra have assumed unit throughput and a perfect host-centered wavelength reference. '
        'Single-template RVs profile continuum and line strength. The joint fit fixes templates, ratios and geometry. '
        'Green bands show local conditional 1-sigma host errors where both velocities are identifiable. '
        'The featureless-WD secondary velocity is unconstrained, so that panel has no joint velocity band. '
        'All errors condition on known geometry/templates and independent assumed spectral noise. '
        'These spectra provide a controlled blend experiment; stellar atmosphere mismatch, wavelength calibration, '
        'RVS selection, correlated noise and orbital RV evolution remain untested.\n')


def replot(out):
    """Regenerate display products only from retained numerical results."""
    out = Path(out)
    summary = out / 'summary.json'
    spectra = out / 'spectra.npz'
    hashes = {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
              for path in (summary, spectra)}
    metadata = json.loads(summary.read_text())
    with np.load(spectra, allow_pickle=False) as arrays:
        plot(out, arrays, metadata['cases'])
    if any(hashlib.sha256((out / name).read_bytes()).hexdigest() != value
           for name, value in hashes.items()):
        raise RuntimeError('plot-only operation changed numerical inputs')
    (out / 'plot_provenance.json').write_text(json.dumps(dict(
        operation='plot_only; no fits or new noise draws', input_sha256=hashes,
        plotting_code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()), indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, help='new output directory, or existing directory for --plot-only')
    parser.add_argument('--plot-only', action='store_true', help='read saved NPZ/summary and regenerate figures/caption without fitting')
    args = parser.parse_args()
    replot(args.out) if args.plot_only else run(args.out)
