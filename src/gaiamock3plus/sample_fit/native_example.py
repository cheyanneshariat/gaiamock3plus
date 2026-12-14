"""Labeled native-schema *simulation* fixture for a restricted DR4 tutorial.

No observations are downloaded or represented as released Gaia images. The
synthetic identifiers encode FoV and CCD row but do not encode real OBMT. CCD
epochs remain simultaneous within each input simulated transit. Sample errors
are supplied externally from the simulation, never invented as a Gaia column.
"""

import numpy as np
from astropy.table import Table

from gaiamock3plus import dr4_epoch_image as native


EXPOSURE_S = 4.42


def to_native_al(data, source_id):
    """Represent one synthetic AL measurement per visit in the native fixture schema."""
    sid = native._identifier(source_id, 'source_id')
    n = len(data.t_ast_yr)
    times = native._REF_FROM_J2010_NS + np.rint(data.t_ast_yr * native._NS_PER_YEAR).astype(np.int64)

    def repeat(values):
        return np.repeat(values[:, None], 10, axis=1)

    # Nine equal-weight CCD entries preserve the generated visit value and
    # error after binning. These entries are a serialization fixture.
    return Table(dict(source_id=np.full(n, sid, dtype=np.int64),
        transit_id=np.arange(n, dtype=np.int64) + 2**57,
        ra0=np.full(n, 150.), dec0=np.full(n, 20.),
        obs_time_tcb=repeat(times), obs_time_bary_corr=np.zeros(n),
        scan_pos_angle=repeat(np.rad2deg(data.psi)), parallax_factor_al=data.plx_factor,
        centroid_pos_al=repeat(data.ast_obs), centroid_pos_error_al=repeat(data.ast_err * 3),
        used_by_agis_al=np.tile([False] + [True] * 9, (n, 1)),
        ccd_proc_flags=np.zeros((n, 10), dtype=np.int16)))


def _shape(data, name, expected):
    value = np.asarray(data[name], float)
    if value.shape != expected or not np.all(np.isfinite(value)):
        raise ValueError(f'{name} must have finite shape {expected}')
    return value


def to_native_mock(data, source_id):
    """Translate simulated 1D 8-CCD windows into draft-native tables.

    Returns image_rows, astrometry_rows, variance_provider, exposure_s and
    provenance in a dictionary. data must supply explicit FoV labels, counts,
    sigma, x, t, psi, plx_factor and background. Input t is years from J2017.5
    TCB. Use 18 AL samples for WC1 or 12 for WC2. Background is electrons/sample,
    converted to e-/pixel/s for a nominal 12-pixel AC bin and explicitly assumed
    4.42-second exposure.
    """
    sid = native._identifier(source_id, 'source_id')
    if data.get('window', '1d') != '1d':
        raise ValueError('native tutorial fixture supports 1D windows only')
    counts = np.asarray(data['counts'], float)
    if counts.ndim != 3 or counts.shape[1] != 8 or counts.shape[2] not in (12, 18) or counts.shape[0] < 1:
        raise ValueError('fixture needs (n_transits, 8, n_samples) with 12 or 18 AL samples')
    window_class = 'wc2' if counts.shape[-1] == 12 else 'wc1'
    g_class, af1_size, al_samples = native._WINDOW_CLASSES[window_class]
    n = len(counts)
    counts = _shape(data, 'counts', counts.shape)
    sigma = _shape(data, 'sigma', counts.shape)
    x = _shape(data, 'x', counts.shape)
    if np.any(sigma <= 0):
        raise ValueError('simulation sigma must be positive')
    t, psi, pf = (_shape(data, key, (n,)) for key in ('t', 'psi', 'plx_factor'))
    fov = np.asarray(data.get('fov'))
    if fov.shape != (n,) or not np.all(np.isin(fov, (1, 2))):
        raise ValueError('supply explicit simulated FoV labels 1/2 in data["fov"]')
    try:
        background = np.broadcast_to(np.asarray(data['background'], float), counts.shape)
    except ValueError as exc:
        raise ValueError('simulation background must broadcast to sample arrays') from exc
    if not np.all(np.isfinite(background)) or np.any(background < 0):
        raise ValueError('simulation background must be finite and nonnegative')
    if not np.all(background == background[..., :1]):
        raise ValueError('native fixture needs constant background within each CCD window')
    spacing = np.median(np.diff(x, axis=-1), axis=-1)
    if not np.allclose(np.diff(x, axis=-1), spacing[..., None], rtol=0, atol=1e-10):
        raise ValueError('native fixture requires affine sample coordinates within each CCD')
    if np.any(np.abs(spacing - 58.933) > 0.1):
        raise ValueError('native fixture requires nominal AL pixel sizes')
    input_pf_ac = data.get('plx_factor_ac')
    pf_ac = np.zeros(n) if input_pf_ac is None else np.asarray(input_pf_ac, float)
    if pf_ac.shape != (n,) or not np.all(np.isfinite(pf_ac)):
        raise ValueError('plx_factor_ac must be finite per transit when supplied')

    image_rows, astrometry_rows, variances = [], [], {}
    for k in range(n):
        # High bits distinguish synthetic transits; low bits preserve the exact
        # published FoV (zero-based in the bit field) and CCD-row encodings.
        tid = np.int64((2**57 + k * 2**17) | ((int(fov[k]) - 1) << 15) | (3 << 12))
        geometry = np.zeros(10)
        geometry[2:] = x[k, :, 0]
        size_al = np.full(10, 58.933)
        size_al[2:] = spacing[k]
        rate = np.zeros(10)
        rate[2:] = background[k, :, 0] / (EXPOSURE_S * 12)
        angles = np.full(10, np.rad2deg(psi[k]))
        acquisition = np.full(10, 0x40, dtype=np.uint8)
        acquisition[:2] = 0x80
        flags = np.zeros(20, dtype=np.int16)
        flags[:2] = 0x400
        image_rows.append(dict(
            source_id=sid, transit_id=tid, ccd_row=np.int8(3), g_class=np.int8(g_class),
            ra0=float(data.get('ra0', 0.0)), dec0=float(data.get('dec0', 0.0)),
            n_samp_al=np.array([0, af1_size] + [al_samples] * 8, dtype=np.int8),
            n_samp_ac=np.ones(10, dtype=np.int8),
            sample_pos_al=geometry, sample_pos_ac=np.zeros(10),
            sample_size_al=size_al, sample_size_ac=np.full(10, 176.8),
            shear_term_al=np.zeros(10), shear_term_ac=np.zeros(10),
            scan_pos_angle=angles, parallax_factor_al=pf[k], parallax_factor_ac=pf_ac[k],
            shape_af=np.full(al_samples, 11, dtype=np.int8), aocs_update=np.zeros(10, dtype=np.int8),
            ccd_acq_flags=acquisition, ccd_proc_flags=flags,
            gates=np.zeros(10, dtype=np.int8), background=rate, background_err=np.zeros(10),
            transit_acq_flags=np.int16(0x2030), transit_proc_flags=np.int16(0x24),
            af19_samples=np.r_[np.zeros(af1_size), counts[k].ravel()],
        ))
        offset_ns = int(np.rint(t[k] * native._NS_PER_YEAR))
        time_ns = native._REF_FROM_J2010_NS + offset_ns
        if not np.iinfo(np.int64).min <= time_ns <= np.iinfo(np.int64).max:
            raise ValueError('simulated time is outside int64 nanosecond range')
        astrometry_rows.append(dict(
            source_id=sid, transit_id=tid,
            ra0=float(data.get('ra0', 0.0)), dec0=float(data.get('dec0', 0.0)),
            ccd_proc_flags=flags[:10].copy(),
            obs_time_tcb=np.full(10, time_ns, dtype=np.int64), obs_time_bary_corr=0.0,
        ))
        for ccd in range(2, 10):
            variances[(sid, tid, ccd)] = sigma[k, ccd - 2].copy() ** 2

    image = Table(rows=image_rows)
    astrometry = Table(rows=astrometry_rows)
    for table in (image, astrometry):
        for name in table.colnames:
            if name in native._NATIVE_UNITS:
                table[name].unit = native._NATIVE_UNITS[name]
    provenance = dict(
        interpretation='SIMULATION: native draft-schema tutorial fixture',
        released_gaia_data=False, schema=native.SCHEMA,
        variance_source='externally supplied original simulation sigma squared',
        exposure_s=EXPOSURE_S, barycentric_correction_ns=0,
        ccd_time_assumption='same simulated epoch for all CCDs in a transit',
        identifier_assumption='synthetic high bits, valid FoV and row bits; no real OBMT',
        ac_geometry_assumption='nominal 12-pixel AC bin, zero AC offsets and shears',
        ac_parallax_factor_assumption='input factor or an unused zero placeholder for 1D data',
        reference_point_assumption='input ra0/dec0 or an explicit synthetic origin at (0,0) deg',
    )
    image.meta.update(provenance)
    astrometry.meta.update(provenance)

    def variance_provider(context):
        key = (context['source_id'], context['transit_id'], context['ccd_index'])
        try:
            return variances[key].copy()
        except KeyError as exc:
            raise ValueError('variance requested outside this simulation fixture') from exc

    return dict(image_rows=image, astrometry_rows=astrometry,
                variance_provider=variance_provider, exposure_s=EXPOSURE_S,
                source_id=sid, colours=data.get('nu'), window_class=window_class, provenance=provenance)


def read_native_mock(fixture):
    """Read the labeled fixture through the same restricted native adapter."""
    d = native.epoch_image_from_dr4(
        fixture['image_rows'], fixture['astrometry_rows'],
        source_id=fixture['source_id'], time_mode=native.TIME_MODE,
        exposure_s=fixture['exposure_s'], variance_provider=fixture['variance_provider'],
        colours=fixture['colours'], window_class=fixture.get('window_class', 'wc1'))
    d['metadata']['fixture_provenance'] = dict(fixture['provenance'])
    return d
