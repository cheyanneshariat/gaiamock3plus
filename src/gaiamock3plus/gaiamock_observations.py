"""Read measured along-scan centroids in the Gaia DR4 prerelease schema.

The June 2026 ESA file follows the draft DPAC data model, epoch_astrometry
section, pp. 176–194. The reader accepts that product's native table layout.
"""

from os import PathLike

from astropy import units as u
from astropy.table import Table
import numpy as np


REFERENCE_EPOCH_JD_TCB = 2457936.875
_REFERENCE_EPOCH_NS_FROM_J2010 = (2739 * 86400 + 32400) * 10**9
_NS_PER_JULIAN_YEAR = 365.25 * 86400 * 10**9
_CCD_COUNT = 10
_VECTOR_FIELDS = {
    'obs_time_tcb': 'i',
    'scan_pos_angle': 'f',
    'centroid_pos_al': 'f',
    'centroid_pos_error_al': 'f',
    'used_by_agis_al': 'b',
    'ccd_proc_flags': 'iu',
}
_NATIVE_UNITS = {
    'ra0': u.deg, 'dec0': u.deg, 'scan_pos_angle': u.deg,
    'obs_time_tcb': u.ns, 'obs_time_bary_corr': u.ns,
    'centroid_pos_al': u.mas, 'centroid_pos_error_al': u.mas,
    'agis_source_excess_noise': u.mas,
    'parallax_factor_al': u.dimensionless_unscaled,
}
_CCD_DTYPES = {
    't_ast_yr': float, 'psi': float, 'plx_factor': float, 'ast_obs': float,
    'ast_err': float, 'transit_id': np.int64, 'ccd_index': np.int8,
    'ccd_proc_flags': np.int16, 'obs_time_tcb_ns': np.int64,
    'obs_time_bary_corr_ns': float,
}
_BINNED_KEYS = ('t_ast_yr', 'psi', 'plx_factor', 'ast_obs', 'ast_err', 'transit_id')


def _window_time_reference(windows):
    keys = ("time_scale", "reference_epoch_jd")
    if all(key in windows for key in keys):
        return {key: windows[key] for key in keys}
    if windows.get("native_epoch_image", False):
        return dict(time_scale="TCB", reference_epoch_jd=REFERENCE_EPOCH_JD_TCB)
    return None


def _source_identifier(source_id):
    if isinstance(source_id, str) and source_id.isascii() and source_id.isdecimal():
        source_id = int(source_id)
    if (isinstance(source_id, (bool, np.bool_))
            or not isinstance(source_id, (int, np.integer))
            or not 0 < int(source_id) <= np.iinfo(np.int64).max):
        raise ValueError('source_id must be an exact positive int64 or decimal string')
    return np.int64(source_id)


def _identifier_column(table, name):
    values = np.ma.asarray(table[name])
    if (values.ndim != 1 or values.dtype.kind not in 'iu'
            or values.dtype.itemsize != np.dtype(np.int64).itemsize
            or np.any(np.ma.getmaskarray(values))
            or np.any(values <= 0) or np.any(values > np.iinfo(np.int64).max)):
        raise ValueError(f'{name} requires unmasked positive 64-bit integers')
    return np.asarray(values, dtype=np.int64)


def _vector(row, name):
    values = np.ma.asarray(row[name])
    if values.shape != (_CCD_COUNT,) or values.dtype.kind not in _VECTOR_FIELDS[name]:
        raise ValueError(f'{name} has unexpected type or length in transit {row["transit_id"]}')
    if name == 'obs_time_tcb' and values.dtype.itemsize != np.dtype(np.int64).itemsize:
        raise ValueError('obs_time_tcb requires signed 64-bit integer nanoseconds')
    return values


def read_epoch_astrometry(
    path_or_table, source_id, *, binned=True, min_used_by_agis=3,
    min_good_ccd=6, ccd_outlier_sigma=5.0, add_agis_excess_noise=False,
    shared_visit_error_mas=0.,
):
    """Return GaiaMock along-scan arrays and exact CCD/visit provenance.

    Pass a local table path or an Astropy Table in the native DR4 prerelease
    layout. AL positions are in mas from the supplied (ra0, dec0) tangent
    point. The projection of east and north is east*sin(psi)+north*cos(psi).
    Times are barycentric TCB Julian years from J2017.5. Input with other
    declared units, split tangent points, or duplicate visit IDs is rejected.

    The default cuts match the native GaiaMock prerelease benchmark. Use
    positive-error, finite CCDs marked used-by-AGIS in AL. Require enough
    of those CCDs and enough zero processing flags in the visit. Mask CCDs
    more than the specified number of their errors from the visit median.
    Check `outcomes` for accepted CCD indices and excluded visit reasons.
    Applying these cuts to real sources conditions the sample on Gaia's
    processing. It is not a completeness or false alarm calibration.

    Binned results use inverse-variance weights for the observation, time
    and circular angle. The average angle and time approximate the average
    model across the CCDs. Fit `ccd_data` or integrate its actual design
    when within-visit changes matter. Formal errors include calibration
    excess noise. Source excess noise is added in quadrature per CCD only
    when explicitly requested, to compare with catalog AGIS weighting.
    A supplied shared_visit_error_mas adds a variance once to each binned
    visit. It preserves the formal within-visit weights and raw CCD errors.
    Estimate this extra error independently. The native table supplies no
    correlation coefficients. This term assumes independence between visits.
    """
    sid = _source_identifier(source_id)
    if isinstance(path_or_table, (str, PathLike)):
        path = str(path_or_table)
        table = Table.read(path)
    elif isinstance(path_or_table, Table):
        path = None
        table = path_or_table
    else:
        raise TypeError('pass a local path or an Astropy Table')

    required = set(_VECTOR_FIELDS) | {
        'source_id', 'transit_id', 'ra0', 'dec0', 'obs_time_bary_corr', 'parallax_factor_al',
    }
    if add_agis_excess_noise:
        required.add('agis_source_excess_noise')
    missing = required - set(table.colnames)
    if missing:
        raise ValueError(f'native epoch_astrometry fields missing: {", ".join(sorted(missing))}')
    for name in _NATIVE_UNITS.keys() & set(table.colnames):
        unit = table[name].unit
        if unit is not None and unit != _NATIVE_UNITS[name]:
            raise ValueError(f'{name} must use native unit {_NATIVE_UNITS[name]}, got {unit}')
    for name, value, minimum in (
        ('min_used_by_agis', min_used_by_agis, 1), ('min_good_ccd', min_good_ccd, 0),
    ):
        if (isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer))
                or not minimum <= value <= _CCD_COUNT):
            raise ValueError(f'{name} must be an integer in [{minimum}, {_CCD_COUNT}]')
    if not np.isfinite(ccd_outlier_sigma) or ccd_outlier_sigma <= 0:
        raise ValueError('ccd_outlier_sigma must be positive and finite')
    shared_visit_error_mas = float(shared_visit_error_mas)
    if not np.isfinite(shared_visit_error_mas) or shared_visit_error_mas < 0:
        raise ValueError('shared_visit_error_mas must be finite and nonnegative')
    if shared_visit_error_mas and not binned:
        raise ValueError('shared_visit_error_mas requires binned visits')

    source_ids = _identifier_column(table, 'source_id')
    rows = table[source_ids == sid]
    if not len(rows):
        raise KeyError(f'source {sid} is absent from epoch_astrometry')
    transit_ids = _identifier_column(rows, 'transit_id')
    if len(np.unique(transit_ids)) != len(rows):
        raise ValueError(f'duplicate transit_id for source {sid}')
    solution_id = None
    if 'solution_id' in rows.colnames:
        solutions = np.unique(_identifier_column(rows, 'solution_id'))
        if len(solutions) != 1:
            raise ValueError(f'mixed solution_id for source {sid}')
        solution_id = solutions[0]

    ra, dec = (np.asarray(np.ma.asarray(rows[name], dtype=float).filled(np.nan))
               for name in ('ra0', 'dec0'))
    if not (0 <= ra[0] < 360 and -90 <= dec[0] <= 90
            and np.all(ra == ra[0]) and np.all(dec == dec[0])):
        raise ValueError(f'invalid or changing tangent point for source {sid}')

    ccd_data = {key: [] for key in _CCD_DTYPES}
    binned_data = {key: [] for key in _BINNED_KEYS}
    outcomes = []
    for row, tid in zip(rows, transit_ids):
        vectors = {name: _vector(row, name) for name in _VECTOR_FIELDS}
        used = vectors['used_by_agis_al'].filled(False)
        flags = vectors['ccd_proc_flags']
        obs = vectors['centroid_pos_al'].astype(float).filled(np.nan)
        error = vectors['centroid_pos_error_al'].astype(float).filled(np.nan)
        angles = vectors['scan_pos_angle'].astype(float).filled(np.nan)
        times = vectors['obs_time_tcb']
        good = (used & np.isfinite(obs) & np.isfinite(error) & (error > 0)
                & (times > 0).filled(False) & np.isfinite(angles)
                & ~np.ma.getmaskarray(flags))
        entry = {
            'transit_id': tid, 'ccd_used_by_agis': tuple(np.flatnonzero(used)),
            'ccd_considered': tuple(np.flatnonzero(good)), 'ccd_accepted': (),
        }
        for name in ('multipeak', 'blended'):
            if name in rows.colnames:
                entry[name] = None if np.ma.is_masked(row[name]) else bool(row[name])
        outcomes.append(entry)
        bary = row['obs_time_bary_corr']
        pf = row['parallax_factor_al']
        if np.ma.is_masked(bary) or np.ma.is_masked(pf) or not np.all(np.isfinite([bary, pf])):
            entry['reason'] = 'missing_transit_geometry'
            continue
        if np.count_nonzero(good) < min_used_by_agis:
            entry['reason'] = 'too_few_usable_agis_ccds'
            continue
        if np.count_nonzero((flags == 0).filled(False)) < min_good_ccd:
            entry['reason'] = 'too_few_unflagged_ccds'
            continue
        if add_agis_excess_noise:
            excess = row['agis_source_excess_noise']
            if np.ma.is_masked(excess) or not np.isfinite(excess) or excess < 0:
                raise ValueError(f'invalid AGIS source excess noise in transit {tid}')
            error = np.hypot(error, excess)
        median = np.median(obs[good])
        good[good] = np.abs(obs[good] - median) <= ccd_outlier_sigma * error[good]
        if np.count_nonzero(good) < min_used_by_agis:
            entry['reason'] = 'too_few_ccds_after_clipping'
            continue

        indices = np.flatnonzero(good)
        entry['ccd_accepted'] = tuple(indices)
        entry['reason'] = 'accepted'
        time_ns = np.asarray(times[good], dtype=np.int64)
        time_yr = ((time_ns - _REFERENCE_EPOCH_NS_FROM_J2010) + float(bary)) / _NS_PER_JULIAN_YEAR
        psi = np.deg2rad(angles[good])
        error = error[good]
        values = {
            't_ast_yr': time_yr, 'psi': psi, 'plx_factor': np.full(len(indices), pf, dtype=float),
            'ast_obs': obs[good], 'ast_err': error, 'transit_id': np.full(len(indices), tid),
            'ccd_index': indices, 'ccd_proc_flags': np.asarray(flags[good]),
            'obs_time_tcb_ns': time_ns,
            'obs_time_bary_corr_ns': np.full(len(indices), bary, dtype=float),
        }
        for name, value in values.items():
            ccd_data[name].extend(value)
        if binned:
            error_scale = np.min(error)
            weights = (error_scale / error)**2
            total_weight = np.sum(weights)
            weights /= total_weight
            direction = np.arctan2(weights @ np.sin(psi), weights @ np.cos(psi))
            visit_error = error_scale / np.sqrt(total_weight)
            if shared_visit_error_mas:
                visit_error = np.hypot(visit_error, shared_visit_error_mas)
            values = (weights @ time_yr, direction % (2 * np.pi), pf,
                      weights @ obs[good], visit_error, tid)
            for name, value in zip(_BINNED_KEYS, values):
                binned_data[name].append(value)

    ccd_data = {name: np.asarray(values, dtype=_CCD_DTYPES[name])
                for name, values in ccd_data.items()}
    if binned:
        data = {name: np.asarray(values, dtype=_CCD_DTYPES[name])
                for name, values in binned_data.items()}
    else:
        data = ccd_data.copy()
    data.update(
        source_id=sid, solution_id=solution_id, ra0=float(ra[0]), dec0=float(dec[0]),
        binned=bool(binned), ccd_data=ccd_data, outcomes=outcomes,
        metadata={
            'input_path': path, 'schema': 'Gaia DR4 June 2026 prerelease epoch_astrometry',
            'coordinate_kind': 'measured_local_plane_al_mas',
            'time_scale': 'barycentric TCB', 'time_unit': 'Julian year',
            'reference_epoch_jd_tcb': REFERENCE_EPOCH_JD_TCB,
            'error_model': ('independent CCD formal errors plus a shared error per visit'
                            if shared_visit_error_mas else 'independent CCD formal errors'),
            'shared_visit_error_mas': shared_visit_error_mas,
            'includes_agis_source_excess_noise': bool(add_agis_excess_noise),
            'min_used_by_agis': min_used_by_agis, 'min_good_ccd': min_good_ccd,
            'ccd_outlier_sigma': ccd_outlier_sigma,
        },
    )
    return data
