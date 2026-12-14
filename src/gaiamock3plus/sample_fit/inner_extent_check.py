"""Independent two-light-source check of the point-photocenter approximation.

SIMULATION/SENSITIVITY ONLY. No noise draw, orbit fit or period search is made.
Usage from the checkout: python sample_fit/inner_extent_check.py --out NEW.json
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

for variable in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
                 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[variable] = '1'

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from scipy.ndimage import gaussian_filter1d
from gaiamock3plus import gaiamock as gm
from gaiamock3plus import gaiamock_samples as gs


GEOMETRIES = ((150.0, 20.0), (210.0, -35.0))
PERIOD_DAYS, ECC, PHASE = 400.0, 0.3, 0.8
LIGHT_FRACTION, MASS_FRACTION = 0.2, 0.375
NU, BACKGROUND, READ_NOISE = 1.48, 20.0, 4.5


def relative_orbit_al(t, psi):
    """Independent Newton Kepler solution and projected unit-semimajor orbit."""
    mean = (2 * np.pi * t * 365.25 / PERIOD_DAYS - PHASE + np.pi) % (2 * np.pi) - np.pi
    eccentric = mean.copy()
    for _ in range(12):
        eccentric -= (eccentric - ECC * np.sin(eccentric) - mean) / (1 - ECC * np.cos(eccentric))
    residual = float(np.max(np.abs(eccentric - ECC * np.sin(eccentric) - mean)))
    if residual > 1e-13:
        raise RuntimeError('independent Kepler solution failed its residual check')
    plane_x = np.cos(eccentric) - ECC
    plane_y = np.sqrt(1 - ECC**2) * np.sin(eccentric)
    omega, node, cos_inclination = 0.5, 1.0, 0.45
    along_node = np.cos(omega) * plane_x - np.sin(omega) * plane_y
    perpendicular = cos_inclination * (np.sin(omega) * plane_x + np.cos(omega) * plane_y)
    east = np.sin(node) * along_node + np.cos(node) * perpendicular
    north = np.cos(node) * along_node - np.sin(node) * perpendicular
    return east * np.sin(psi) + north * np.cos(psi), residual


def project_out_photometry(vector, profile, sigma):
    """Remove weighted source-flux/background columns independently per window."""
    z = np.stack((profile / sigma, np.ones_like(profile) / sigma), axis=-1)
    normal = np.einsum('...si,...sj->...ij', z, z)
    rhs = np.einsum('...si,...s->...i', z, vector)
    beta = np.linalg.solve(normal, rhs[..., None])[..., 0]
    return vector - np.einsum('...si,...i->...s', z, beta)


def discrepancy(relative_al, fov, counts, smooth_mas):
    """Noiseless profile mismatch and its first-order centroid response."""
    # Component barycentric positions and light centroid are constructed
    # explicitly. No fitter position/pull model supplies this calculation.
    first = -MASS_FRACTION * relative_al
    second = (1 - MASS_FRACTION) * relative_al
    photocenter = (1 - LIGHT_FRACTION) * first + LIGHT_FRACTION * second
    phases = ((np.arange(8) + 0.5) / 8 - 0.5) * gs.PIX
    grid = (np.arange(18) - 8.5) * gs.PIX
    offset = phases[:, None] + grid
    x = photocenter[:, None, None] + offset[None, :, :]
    table = {}
    for field in (1, 2):
        raw = gs.gaia_lsf_density(NU, field)
        table[field] = gaussian_filter1d(raw, smooth_mas / 0.1) if smooth_mas else raw

    def profile(position):
        dx = x - np.asarray(position)
        values = np.empty_like(dx)
        for field in (1, 2):
            keep = fov == field
            values[keep] = np.interp(dx[keep], gs._GRID01, table[field], left=0, right=0)
        return values

    point = profile(photocenter[:, None, None])
    two = ((1 - LIGHT_FRACTION) * profile(first[:, None, None])
           + LIGHT_FRACTION * profile(second[:, None, None]))
    sigma = np.sqrt(counts * two + BACKGROUND + READ_NOISE**2)
    delta = counts * (two - point) / sigma
    residual = project_out_photometry(delta, point, sigma)
    h = 0.1
    derivative = counts * (profile(photocenter[:, None, None] + h)
                           - profile(photocenter[:, None, None] - h)) / (2 * h) / sigma
    derivative = project_out_photometry(derivative, point, sigma)
    information = np.sum(derivative**2, axis=-1)
    shift = np.sum(derivative * residual, axis=-1) / information
    position_sigma = 1 / np.sqrt(information)
    after_centroid = residual - derivative * shift[..., None]
    shifted_point = profile(photocenter[:, None, None] + shift[..., None])
    shifted_residual = project_out_photometry(counts * (two - shifted_point) / sigma,
                                             shifted_point, sigma)
    return dict(
        chi2_photo=np.sum(residual**2, axis=-1),
        chi2_first=np.sum(after_centroid**2, axis=-1),
        chi2_shifted=np.sum(shifted_residual**2, axis=-1),
        shift=shift, sigma=position_sigma,
        delta_flux_fraction=np.max(np.abs(two - point), axis=-1) / np.max(point, axis=-1),
    )


def summarize(values, mask):
    take = lambda key: values[key][mask].ravel()
    photo, first, shifted = (take(k) for k in ('chi2_photo', 'chi2_first', 'chi2_shifted'))
    bias, sigma = take('shift'), take('sigma')
    return dict(
        n_ccd_windows=int(len(bias)),
        chi2_after_flux_background=float(photo.sum()),
        chi2_after_first_order_centroid=float(first.sum()),
        centroid_bias_rms_mas=float(np.sqrt(np.mean(bias**2))),
        centroid_bias_max_abs_mas=float(np.max(np.abs(bias))),
        per_ccd_sigma_median_mas=float(np.median(sigma)),
        centroid_bias_over_sigma_rms=float(np.sqrt(np.mean((bias / sigma)**2))),
        centroid_bias_over_sigma_max_abs=float(np.max(np.abs(bias / sigma))),
        first_order_chi2_relative_check=float(abs(shifted.sum() - first.sum()) / max(first.sum(), 1e-30)),
    )


def run():
    start = time.perf_counter()
    nominal_counts = float(gs.counts_for_g(15.0, background=BACKGROUND))
    physical_a = ((1.0 + 0.6) * (PERIOD_DAYS / 365.25)**2)**(1 / 3) * 5.0
    cases = [(a, 'synthetic_angular_size_sensitivity') for a in (1., 3., 6., 12., 25., 50.)]
    cases.append((physical_a, 'keplerian_orbital_scale_reference'))
    rows, histories = [], []
    for geometry, (ra, dec) in enumerate(GEOMETRIES):
        scan = gm.get_gost_one_position(ra, dec, 'dr4')
        psi, jd = gm.fetch_table_element(['scanAngle[rad]', 'ObservationTimeAtBarycentre[BarycentricJulianDateInTCB]'], scan)
        t = np.asarray(gm.rescale_times_astrometry(np.asarray(jd), 'dr4'))
        psi = np.asarray(psi)
        fov = gs.fov_from_times(t)
        relative_unit, kepler_residual = relative_orbit_al(t, psi)
        histories.append(dict(geometry=geometry, ra_deg=ra, dec_deg=dec, n_transits=len(t),
                              n_fov1=int(np.sum(fov == 1)), n_fov2=int(np.sum(fov == 2)),
                              kepler_equation_max_abs_residual=kepler_residual,
                              sha256=hashlib.sha256(np.column_stack((t, psi, fov)).tobytes()).hexdigest()))
        for angular_a, category in cases:
            smooth = discrepancy(angular_a * relative_unit, fov, nominal_counts, smooth_mas=3.0)
            raw = discrepancy(angular_a * relative_unit, fov, nominal_counts, smooth_mas=0.0)
            row = dict(geometry=geometry, relative_semimajor_mas=float(angular_a), category=category,
                       photocenter_semimajor_mas=float(abs(LIGHT_FRACTION - MASS_FRACTION) * angular_a),
                       all=summarize(smooth, np.ones(len(t), bool)))
            for field in (1, 2):
                field_summary = summarize(smooth, fov == field)
                row[f'fov{field}'] = {k: field_summary[k] for k in (
                    'chi2_after_flux_background', 'chi2_after_first_order_centroid',
                    'centroid_bias_rms_mas', 'centroid_bias_over_sigma_rms')}
            raw_summary = summarize(raw, np.ones(len(t), bool))
            row['unsmoothed_digitization_sensitivity'] = {
                k: raw_summary[k] for k in ('chi2_after_flux_background', 'centroid_bias_rms_mas',
                                            'centroid_bias_over_sigma_rms')}
            rows.append(row)
    zero = discrepancy(np.zeros(2), np.array([1, 2]), nominal_counts, smooth_mas=3.0)
    zero_chi2 = float(np.sum(zero['chi2_photo']))
    zero_bias = float(np.max(np.abs(zero['shift'])))
    if zero_chi2 > 1e-20 or zero_bias > 1e-12:
        raise RuntimeError('zero-separation limiting case failed')
    result = dict(
        interpretation='SIMULATION: independent inner-image-extent sensitivity; no orbit fit',
        assumptions=dict(
            g_mag=15.0, nominal_total_inner_counts_per_ccd=nominal_counts,
            background_e_per_sample=BACKGROUND, read_noise_e=READ_NOISE,
            period_days=PERIOD_DAYS, eccentricity=ECC, phase_radians=PHASE,
            omega_radians=0.5, ascending_node_radians=1.0, cos_inclination=0.45,
            secondary_light_fraction=LIGHT_FRACTION, secondary_mass_fraction=MASS_FRACTION,
            both_component_nu_eff_inverse_micron=NU,
            per_transit_ccds=8, subpixel_phases='8 uniform fixed phases spanning one AL pixel',
            window='18 nominal WC1 samples, centered around the true light photocenter',
            lsf='digitized EDR3 mean WC1 profiles per FoV; adopted 3mas Gaussian smoothing',
            smoothing_reason='remove raster/interpolation structure; raw-table sensitivity also retained',
            fov_assignment='inferred from GOST time gaps; ambiguous visits alternate as in project helper',
            noise='expected two-component Poisson + background + read variance, no noise draw',
            counts_calibration='counts_for_g reference-LSF budget; not measured Gaia electrons',
        ),
        orbital_reference=dict(m1_msun=1.0, m2_msun=0.6, parallax_mas=5.0,
                               relative_semimajor_mas=physical_a,
                               photometry='G15 and light fraction assumed independently; no luminosity/extinction model'),
        limitations=[
            'One orientation and orbital phase, two fixed scan geometries; no population inference.',
            'Both components share one color/LSF, an optimistic assumption; different colors untested.',
            'Perfect known point-source LSF, window geometry and independent sample noise.',
            'Centroid response is a first-order local projection, not an orbit-parameter bias.',
            'Global chi2 sums image discrepancy across independent modeled CCDs; no detection threshold is inferred.',
            'A prescribed first-order shift is re-evaluated exactly as a linearization check, not optimized.',
        ], histories=histories, cases=rows,
        checks=dict(zero_separation_chi2=zero_chi2,
                    zero_separation_max_abs_centroid_bias_mas=zero_bias,
                    zero_separation_limit_passed=True,
                    finite_positive_centroid_errors=bool(np.all(zero['sigma'] > 0))),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        supporting_source_sha256={name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
                                   for name in ('gaiamock.py', 'gaiamock_samples.py')},
        lsf_input_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in sorted((ROOT / 'data').glob('gaia_edr3_lsf_*.csv'))},
        numerical_elapsed_seconds=time.perf_counter() - start,
    )
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    result = run()
    def rounded(value):
        if isinstance(value, float):
            return float(f'{value:.9g}')
        if isinstance(value, dict):
            return {key: rounded(item) for key, item in value.items()}
        if isinstance(value, list):
            return [rounded(item) for item in value]
        return value
    result = rounded(result)
    text = json.dumps(result, indent=2, allow_nan=False) + '\n'
    if len(text.encode()) >= 20000:
        text = json.dumps(result, separators=(',', ':'), allow_nan=False) + '\n'
    if len(text.encode()) >= 20000:
        raise ValueError('compact result exceeds the 20KB output budget')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('x') as handle:
        handle.write(text)
    print(json.dumps(dict(output=str(args.out), bytes=len(text.encode()),
                          numerical_seconds=result['numerical_elapsed_seconds'],
                          physical_relative_a_mas=result['orbital_reference']['relative_semimajor_mas'])))
