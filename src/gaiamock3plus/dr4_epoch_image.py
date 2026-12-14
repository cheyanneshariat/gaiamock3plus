"""Restricted Gaia DR4 EPOCH_IMAGE reader, with released ungated WC1 controls.

This adapter supports full-width, wide-flagged, ungated AF2--AF9. The default is
WC1 (g_class=2), with 18 samples. Explicitly select WC2 (g_class=3) for
12-sample windows. Each accepted CCD becomes a separate epoch.
Original source/transit/CCD identities remain available for correlated-error
analysis. Samples stay in nominal-gain electrons, including background.

Draft reference: gaia-dr4-prerelease-draft-data-model_2026-06-26.zip,
pp. 197--218, from https://www.cosmos.esa.int/web/gaia/dr4#datamodel.
The draft has no sample variances, complete pixel masks or image TCB times.
Callers must explicitly select a noise model and the approximation that uses
matched epoch_astrometry centroid times for images. No final DR4 validation
is implied. No network requests are made by this module.
"""

from collections.abc import Mapping

import numpy as np
from astropy import units as u


SCHEMA = 'Gaia DR4 draft 2026-06-26'
TIME_MODE = 'centroid_epoch_approximation'
NOISE_MODEL = 'observed_poisson_plus_read'
# Hernández et al. (2026), Table 2. Earlier image-only visits do not
# share the fitted DR4 astrometric calibration.
_ASTROMETRY_START_OBMT = 1389.113
_NS_PER_YEAR = 86400 * 365.25 * 1e9
_REF_FROM_J2010_NS = (2739 * 86400 + 32400) * 10**9
# g_class, length of the AF1 prefix, and length of each AF2--AF9 window.
_WINDOW_CLASSES = {'wc1': (2, 12, 18), 'wc2': (3, 6, 12)}
_IMAGE_ARRAYS = (
    'n_samp_al', 'n_samp_ac', 'sample_pos_al', 'sample_pos_ac',
    'sample_size_al', 'sample_size_ac', 'shear_term_al', 'shear_term_ac',
    'scan_pos_angle', 'ccd_acq_flags', 'gates', 'aocs_update',
    'background', 'background_err',
)
_NATIVE_UNITS = {
    **{name: u.mas for name in ('sample_pos_al', 'sample_pos_ac',
                               'sample_size_al', 'sample_size_ac',
                               'shear_term_al', 'shear_term_ac',
                               'centroid_pos_al', 'centroid_pos_ac',
                               'centroid_pos_error_al', 'centroid_pos_error_ac')},
    'scan_pos_angle': u.deg, 'ra0': u.deg, 'dec0': u.deg,
    'obs_time_tcb': u.ns, 'obs_time_bary_corr': u.ns,
    'af19_samples': u.electron, 'sm_samples': u.electron,
    'background': u.electron / u.pix / u.s,
    'background_err': u.electron / u.pix / u.s,
}

# The released VO tables quote the electron as a custom unit. Both spellings
# have unit scale. Restrict these aliases to their native image columns.
_ELECTRON_ALIASES = {
    'af19_samples': ("''electron''",), 'sm_samples': ("''electron''",),
    'background': ("'electron'.pixel**-1.s**-1", "'electron'.s**-1.pixel**-1"),
    'background_err': ("'electron'.pixel**-1.s**-1", "'electron'.s**-1.pixel**-1"),
}


def _released_unit(name, declared):
    if name in _ELECTRON_ALIASES and declared is not None and declared != _NATIVE_UNITS[name]:
        if declared.to_string('vounit') in _ELECTRON_ALIASES[name]:
            return _NATIVE_UNITS[name]
    return declared


def _released_image_table(table):
    """Canonicalize released electron labels on a view. Keep input columns intact."""
    changed = {}
    for name in _ELECTRON_ALIASES.keys() & set(table.colnames):
        declared = table[name].unit
        canonical = _released_unit(name, declared)
        if canonical is not declared:
            changed[name] = canonical
    if changed:
        table = table.copy(copy_data=False)
        for name, unit in changed.items():
            table[name].unit = unit
    return table


class EpochImageSupportError(ValueError):
    """The requested source has no supported data; outcomes explain why."""

    def __init__(self, message, outcomes):
        super().__init__(message)
        self.outcomes = outcomes


class EpochProductMissing(ValueError):
    """DataLink returned no rows for the requested product and source."""


def _identifier(value, name):
    if isinstance(value, (bool, np.bool_, float, np.floating)):
        raise ValueError(f'{name} must be an exact integer, never a float')
    if isinstance(value, str):
        if not value.isdecimal():
            raise ValueError(f'invalid {name}')
        value = int(value)
    if not isinstance(value, (int, np.integer)):
        raise ValueError(f'{name} must be an exact integer')
    if not 0 <= int(value) <= np.iinfo(np.int64).max:
        raise ValueError(f'{name} is outside nonnegative int64 range')
    return np.int64(value)


def fov_from_transit_id(transit_id):
    """Decode 1=preceding, 2=following (draft p.199); reject reserved bits."""
    tid = _identifier(transit_id, 'transit_id')
    bits = (int(tid) >> 15) & 0x03
    if bits not in (0, 1):
        raise ValueError('reserved FoV bits in transit_id')
    return 1 + bits


def _rows(rows):
    if rows is None:
        return []
    if isinstance(rows, Mapping):
        return [rows]
    return list(rows)


def _validate_declared_units(row, product):
    """Reject mislabeled native columns before numeric coercion drops units.

    Unitless serialized inputs follow the declared draft schema. If units are
    present, exact native units are required: arcsec or seconds cannot safely
    be interpreted as mas or nanoseconds. This adapter does not convert units.
    """
    names = row.keys() if isinstance(row, Mapping) else getattr(row, 'colnames', ())
    table = getattr(row, 'table', None)
    for name, expected in _NATIVE_UNITS.items():
        if name not in names:
            continue
        value = table[name] if table is not None else row[name]
        declared = _released_unit(name, getattr(value, 'unit', None))
        if declared is not None and u.Unit(declared) != expected:
            raise ValueError(f'{product}.{name} must use native unit {expected}, got {declared}')


def _index(rows, product):
    out = {}
    whole_table = hasattr(rows, 'colnames') and hasattr(rows, 'iterrows')
    if whole_table:
        _validate_declared_units(rows, product)
    for row in _rows(rows):
        if not whole_table:
            _validate_declared_units(row, product)
        try:
            key = (_identifier(row['source_id'], 'source_id'),
                   _identifier(row['transit_id'], 'transit_id'))
        except (KeyError, IndexError) as exc:
            raise ValueError(f'{product} needs source_id and transit_id') from exc
        if key in out:
            raise ValueError(f'duplicate source_id/transit_id in {product}: {key}')
        out[key] = row
    return out


def _array(row, name, size, integer=False, allow_missing=False, allow_masked=False):
    raw = np.ma.asarray(row[name])
    if raw.ndim != 1 or len(raw) != size:
        raise ValueError(f'{name} must be an unmasked length-{size} array')
    if np.any(np.ma.getmaskarray(raw)) and not (allow_missing or allow_masked):
        raise ValueError(f'{name} contains masked values')
    if allow_missing:
        raw = np.ma.asarray(raw, dtype=float).filled(np.nan)
    arr = raw if allow_masked else np.asarray(raw)
    if integer and arr.dtype.kind not in 'iu':
        raise ValueError(f'{name} must have integer dtype')
    if not allow_missing and not np.all(np.isfinite(arr)):
        raise ValueError(f'{name} contains nonfinite values')
    return arr


def _scalar(row, name):
    raw = np.ma.asarray(row[name])
    if raw.ndim != 0 or bool(np.ma.getmaskarray(raw)):
        raise ValueError(f'{name} must be an unmasked scalar')
    value = float(raw)
    if not np.isfinite(value):
        raise ValueError(f'{name} must be finite')
    return value


def _scalar_int(row, name):
    value = _scalar(row, name)
    if value != int(value):
        raise ValueError(f'{name} must be an integer')
    return int(value)


def _value(value, context, name):
    result = value(context) if callable(value) else value
    result = np.asarray(result, float)
    if not np.all(np.isfinite(result)):
        raise ValueError(f'{name} must be finite')
    return result


def _peak_centroid_check(windows, astrometry):
    """Compare the brightest sample and IPD centroid of each accepted CCD."""
    groups = {}
    for i, transit_id in enumerate(windows['transit_id']):
        groups.setdefault(int(transit_id), []).append(i)
    visits = []
    for transit_id, indices in groups.items():
        row = astrometry[(windows['source_id'], transit_id)]
        names = row.keys() if isinstance(row, Mapping) else row.colnames
        centroids = (_array(row, 'centroid_pos_al', 10, allow_missing=True)
                     if 'centroid_pos_al' in names else np.full(10, np.nan))
        offsets = []
        ccds = windows['ccd_index'][indices]
        for i, ccd in zip(indices, ccds):
            counts = windows['counts'][i, 0]
            peaks = np.flatnonzero(counts == counts.max())
            offset = None
            if len(peaks) == 1 and np.isfinite(centroids[ccd]):
                offset = float(windows['x'][i, 0, peaks[0]] - centroids[ccd])
            offsets.append(offset)
        measured = [value for value in offsets if value is not None]
        visits.append(dict(transit_id=transit_id, ccd_indices=ccds.tolist(),
                           peak_minus_centroid_mas=offsets, n_compared=len(measured),
                           span_mas=max(measured)-min(measured) if len(measured) >= 2 else None))
    return visits


def read_epoch_images(image_rows, astrometry_rows, *, time_mode=None,
                      exposure_s=None, noise_model=None, read_noise_e=None,
                      variance_provider=None, source_id=None, colours=None,
                      window_class='wc1', use_wc1_colour_lsf=False, check_peak_centroid=False,
                      native_apertures=False):
    """Return ``sources`` containing fitter dictionaries and an outcome ledger.

    Inputs are Astropy tables or sequences of native-schema row dictionaries.
    Joins use exact int64 (source_id, transit_id), never source_id alone.
    ``time_mode`` must explicitly equal ``centroid_epoch_approximation``.
    ``exposure_s`` is a positive scalar or callable(context); no gate/exposure
    lookup is assumed. It converts native background e-/pixel/s to e-/sample.
    Select ``window_class='wc1'`` or ``'wc2'``. The outcome ledger records
    matched transits of the other class and reports unmatched rows as
    missing a product. Supply class-specific responses and noise for the
    selected samples. Both classes require full AC geometry and the wide
    acquisition flag.

    Choose either ``noise_model='observed_poisson_plus_read'`` with explicit
    ``read_noise_e`` (scalar/callable), or ``variance_provider(context)`` returning
    one strictly positive variance in e- squared per AL sample. The former uses
    max(observed-background, 0) + background + read_noise**2. It is an explicit
    observed-count approximation, excludes background/calibration covariance,
    and is not a released Gaia uncertainty model. Provider context contains
    counts_e, background_e, exposure_s, window_class, g_class, n_samples,
    both native rows, ccd_index and identities.

    Each source dictionary uses x/counts/sigma shape (n_windows,1,n_samples),
    per-CCD t/psi/plx_factor, and background shape (n_windows,1,1). t is Julian years
    from J2017.5 TCB. sample_pos_al identifies the first sample (no half-pixel
    offset); sample_size_al is its spacing. Full native geometry is retained.
    ``colours``, when supplied, is the source/neighbor nu_eff pair in micron^-1.
    Set use_wc1_colour_lsf=True to attach the frozen DR4 profile to accepted
    WC1 windows. Supply component colours here or in the scene proposal.
    Set check_peak_centroid=True for within-visit peak versus published
    centroid offsets in mas. The comparison is diagnostic only.

    Opt in with native_apertures=True to ingest the released per-sample AC
    aperture and unacquired samples for AF2-9. This also accepts the documented
    IPD background alternative, colour fallback, and cropped IPD subwindows.
    Matched centroid, calculated AC, formal error, AGIS use, effective
    wavenumber and charge-injection distance are retained for centroid refits.
    Fit the result with the attached detector line and AC response using
    gaiamock_samples.fit_samples. The strict reader remains the default.
    """
    if time_mode != TIME_MODE:
        raise ValueError(f'explicit time_mode={TIME_MODE!r} is required')
    if exposure_s is None:
        raise ValueError('explicit exposure_s is required for electron background')
    if not isinstance(window_class, str) or window_class not in _WINDOW_CLASSES:
        raise ValueError("window_class must be 'wc1' or 'wc2'")
    g_class, af1_size, al_samples = _WINDOW_CLASSES[window_class]
    if not isinstance(use_wc1_colour_lsf, (bool, np.bool_)):
        raise ValueError('use_wc1_colour_lsf must be a boolean')
    if not isinstance(check_peak_centroid, (bool, np.bool_)):
        raise ValueError('check_peak_centroid must be a boolean')
    if not isinstance(native_apertures, (bool, np.bool_)):
        raise ValueError('native_apertures must be a boolean')
    if native_apertures:
        if use_wc1_colour_lsf or check_peak_centroid:
            raise ValueError('native_apertures requires a detector line response and its own pixel fit')
        from gaiamock3plus.sample_fit.dr4_ac_aperture import decode_shape, AC_PITCH_MAS
    if use_wc1_colour_lsf and window_class != 'wc1':
        raise ValueError('the DR4 colour response requires ungated 18-sample WC1')
    sample_indices = np.arange(al_samples)
    if variance_provider is None:
        if noise_model != NOISE_MODEL or read_noise_e is None:
            raise ValueError('supply an explicit noise_model and read_noise_e, or variance_provider')
    elif not callable(variance_provider) or noise_model is not None or read_noise_e is not None:
        raise ValueError('variance_provider must be callable and used alone')
    if use_wc1_colour_lsf and np.ma.is_masked(colours):
        raise ValueError('component colours for the WC1 response must be measured')
    if colours is not None:
        colours = np.asarray(colours, float)
        if colours.shape != (2,) or not np.all(np.isfinite(colours)):
            raise ValueError('colours must contain two finite effective wavenumbers')
    selected = None if source_id is None else _identifier(source_id, 'source_id')
    images = _index(image_rows, 'epoch_image')
    astrometry = _index(astrometry_rows, 'epoch_astrometry')
    outcomes, windows = [], {}

    def record(key, status, reason, ccd=None, detail=None):
        item = dict(source_id=key[0], transit_id=key[1], ccd_index=ccd,
                    status=status, reason=reason)
        if detail is not None:
            item['detail'] = str(detail)
        outcomes.append(item)

    for key, row in images.items():
        if selected is not None and key[0] != selected:
            continue
        if key not in astrometry:
            record(key, 'missing', 'missing_epoch_astrometry')
            continue
        ast = astrometry[key]
        try:
            fov = fov_from_transit_id(key[1])
            row_number = _scalar_int(row, 'ccd_row')
            if row_number not in range(1, 8) or row_number != ((int(key[1]) >> 12) & 7):
                raise ValueError('ccd_row disagrees with transit_id or is invalid')
            gclass = _scalar_int(row, 'g_class')
            if gclass != g_class:
                reason = 'unselected_window_class' if gclass in (2, 3) else 'unsupported_window_class'
                record(key, 'unsupported', reason, detail=gclass)
                continue
            integer_fields = ('n_samp_al', 'n_samp_ac', 'ccd_acq_flags', 'gates', 'aocs_update')
            fields = {name: _array(row, name, 10, integer=name in integer_fields,
                                   allow_missing=name not in integer_fields,
                                   allow_masked=name in integer_fields)
                      for name in _IMAGE_ARRAYS}
            flags = _array(row, 'ccd_proc_flags', 20, integer=True, allow_masked=True)
            ast_flags = _array(ast, 'ccd_proc_flags', 10, integer=True, allow_masked=True)
            times = _array(ast, 'obs_time_tcb', 10, integer=True, allow_masked=True)
            bary = _scalar(ast, 'obs_time_bary_corr')
            shape = _array(row, 'shape_af', al_samples, integer=True)
            cropped = np.any(shape != 11)
            if cropped and not native_apertures:
                record(key, 'unsupported', 'truncated_or_trimmed_window')
                continue
            transit_acq = _scalar_int(row, 'transit_acq_flags')
            expected_acquisition = 0x20 if native_apertures and cropped else 0x30
            bad_acquisition = 0x40 if native_apertures else (0x1000 | 0x40)
            if (transit_acq & expected_acquisition) != expected_acquisition or transit_acq & bad_acquisition:
                record(key, 'unsupported', 'non_nominal_transit_geometry')
                continue
            transit_proc = _scalar_int(row, 'transit_proc_flags')
            allowed_strategies = (0, 1, 2, 3, 4) if native_apertures else (0, 4)
            forbidden_transit_flags = 0xF800 if native_apertures else 0xFC80
            if (transit_proc & 0xF) not in allowed_strategies or transit_proc & forbidden_transit_flags:
                record(key, 'rejected', 'transit_processing_flags')
                continue
            if native_apertures:
                aperture_lo, aperture_hi, active = decode_shape(shape)
                if active.sum() < 5:
                    record(key, 'unsupported', 'too_few_active_samples')
                    continue
                sky_area = (aperture_hi - aperture_lo) / AC_PITCH_MAS
            ref = (_scalar(row, 'ra0'), _scalar(row, 'dec0'))
            if ref != (_scalar(ast, 'ra0'), _scalar(ast, 'dec0')):
                raise ValueError('image and astrometry reference points differ')
            pf = _scalar(row, 'parallax_factor_al')
            pf_ac = _scalar(row, 'parallax_factor_ac')
            samples = np.ma.asarray(row['af19_samples'])
            expected = af1_size + al_samples * (7 if row_number == 4 else 8)
            if (native_apertures and row_number == 4 and samples.ndim == 1
                    and samples.size == expected + 1 and np.ma.is_masked(samples[-1])):
                samples = samples[:-1]
            if samples.ndim != 1 or samples.size != expected:
                raise ValueError(f'af19_samples must have {expected} flattened elements')
        except (KeyError, IndexError) as exc:
            record(key, 'missing', 'missing_native_field', detail=exc)
            continue
        except (ValueError, TypeError, OverflowError) as exc:
            record(key, 'rejected', 'invalid_native_data', detail=exc)
            continue

        for ccd in range(2, 10):
            if ccd == 9 and row_number == 4:
                record(key, 'missing', 'ccd_not_installed', ccd)
                continue
            needed = [fields[name][ccd] for name in integer_fields]
            needed.extend((flags[ccd], flags[ccd + 10], ast_flags[ccd], times[ccd]))
            if any(np.ma.is_masked(value) for value in needed):
                record(key, 'missing', 'missing_ccd_metadata', ccd)
                continue
            if fields['ccd_acq_flags'][ccd] & 0x80:
                record(key, 'missing', 'missing_ccd_window', ccd)
                continue
            if fields['gates'][ccd] != 0:
                record(key, 'unsupported', 'gated_window', ccd)
                continue
            acquisition = fields['ccd_acq_flags'][ccd]
            valid_acquisition = acquisition == 0x40 or (
                native_apertures and acquisition == 0x50 and not active.all()
            )
            if not valid_acquisition or fields['aocs_update'][ccd] != 0:
                reason = ('narrow_window_acquisition' if window_class == 'wc2' and acquisition == 0
                          else 'non_nominal_ccd_acquisition')
                record(key, 'unsupported', reason, ccd)
                continue
            if native_apertures:
                ipd_image = int(flags[ccd]) & 0xffff
                ipd_ast = int(ast_flags[ccd]) & 0xffff
                # These flags describe the IPD scene or sky fit. Unknown
                # discarded samples, detector artifacts and CI stay excluded.
                ipd_flags = 0x4010
                if cropped and (ipd_image & 0x210) == (ipd_ast & 0x210) == 0x210:
                    ipd_flags |= 0x0200
                codes = (0, 1, 2, 4, 5, 8, 9)
                good_processing = (
                    not (int(flags[ccd + 10]) & ~0x40)
                    and all(not (v & ~(ipd_flags | 0xf)) and (v & 0xf) in codes
                            for v in (ipd_image, ipd_ast))
                )
            else:
                good_processing = flags[ccd] == 0 and flags[ccd + 10] == 0 and ast_flags[ccd] == 0
            if not good_processing:
                record(key, 'rejected', 'ccd_processing_flags', ccd)
                continue
            try:
                if any(not np.isfinite(fields[name][ccd]) for name in _IMAGE_ARRAYS):
                    raise ValueError('nonfinite or masked CCD metadata')
                if fields['n_samp_al'][ccd] != al_samples or fields['n_samp_ac'][ccd] != 1:
                    raise ValueError(f'{window_class.upper()} nominal sample counts must be {al_samples} AL by 1 AC')
                if abs(fields['sample_size_al'][ccd] - 58.933) > 0.1:
                    raise ValueError('invalid AL sample size')
                # With one binned AC column, Δz is zero in the released product
                # (Hernández et al., §5.2.1). The documented shape_af, checked
                # above, supplies the 12-pixel footprint independently of Δz.
                # Positive legacy values are harmless because the AC index is 0.
                if fields['sample_size_ac'][ccd] < 0:
                    raise ValueError('AC sampling step must be nonnegative')
                offset = af1_size + (ccd - 2) * al_samples
                native = samples[offset:offset + al_samples]
                if native_apertures:
                    counts = np.ma.asarray(native, dtype=float).filled(np.nan)
                    if not np.isfinite(counts[active]).all():
                        raise ValueError('active samples must be observed and finite')
                    discarded = counts[~active]
                    if np.any(np.isfinite(discarded) & (discarded != 0)):
                        raise ValueError('eliminated sample has nonzero native counts')
                    counts[~active] = 0.0
                else:
                    if np.any(np.ma.getmaskarray(native)):
                        raise ValueError('masked samples require an explicit sample-mask model')
                    counts = np.asarray(native, float)
                    if not np.all(np.isfinite(counts)):
                        raise ValueError('nonfinite samples')
                context = dict(source_id=key[0], transit_id=key[1], ccd_index=ccd,
                               window_class=window_class, g_class=g_class, n_samples=al_samples,
                               image_row=row, astrometry_row=ast, counts_e=counts.copy())
                exposure = _value(exposure_s, context, 'exposure_s')
                if exposure.ndim != 0 or exposure <= 0:
                    raise ValueError('exposure_s must be a positive scalar per CCD')
                bkg_rate = fields['background'][ccd]
                if bkg_rate < 0 or fields['background_err'][ccd] < 0:
                    raise ValueError('negative background rate or error')
                area = sky_area if native_apertures else 12
                background = bkg_rate * float(exposure) * area
                context.update(exposure_s=float(exposure), background_e=background)
                if native_apertures:
                    context.update(sample_valid=active.copy(), background_area_pixels=sky_area.copy())
                if variance_provider is not None:
                    supplied = np.ma.asarray(variance_provider(context))
                    if np.any(np.ma.getmaskarray(supplied)):
                        raise ValueError('variance_provider returned masked variances')
                    variance = np.asarray(supplied, float)
                    if variance.shape != counts.shape:
                        raise ValueError(f'variance_provider must return {al_samples} variances')
                else:
                    read_noise = _value(read_noise_e, context, 'read_noise_e')
                    if read_noise.ndim != 0 or read_noise < 0:
                        raise ValueError('read_noise_e must be a nonnegative scalar per CCD')
                    variance = np.maximum(counts - background, 0) + background + float(read_noise) ** 2
                if native_apertures:
                    # Inactive samples have no likelihood weight. Use a
                    # finite sentinel even if no read noise was requested.
                    variance = np.where(active, variance, 1.0)
                if not np.all(np.isfinite(variance)) or np.any(variance <= 0):
                    raise ValueError('sample variances must be finite and positive')
                # Subtract the integer reference before float conversion, retaining
                # ns precision in the native epoch rather than in a large JD.
                t = (int(times[ccd]) - int(_REF_FROM_J2010_NS) + bary) / _NS_PER_YEAR
                if not -3.1 <= t <= 2.6:
                    raise ValueError('time outside the draft DR4 observing interval; check ns units')
                x = fields['sample_pos_al'][ccd] + sample_indices * fields['sample_size_al'][ccd]
                z = fields['sample_pos_ac'][ccd] + sample_indices * fields['shear_term_ac'][ccd]
                window = dict(
                    transit_id=key[1], ccd_index=ccd, ccd_row=row_number, fov=fov,
                    counts=counts, sigma=np.sqrt(variance), x=x, z=z, t=t,
                    psi=np.deg2rad(fields['scan_pos_angle'][ccd]), pf=pf, pf_ac=pf_ac,
                    background=background, exposure=float(exposure), ref=ref,
                    native_time_ns=times[ccd], bary_corr_ns=bary,
                    geometry=dict(
                        {name: fields[name][ccd] for name in _IMAGE_ARRAYS},
                        image_ccd_proc_flags=flags[ccd],
                        image_ccd_proc_flags_extra=flags[ccd + 10],
                        astrometry_ccd_proc_flags=ast_flags[ccd],
                        transit_acq_flags=transit_acq,
                        image_transit_proc_flags=transit_proc),
                )
                reason = f'clean_ungated_{window_class}'
                if native_apertures:
                    names = ast.keys() if isinstance(ast, Mapping) else ast.colnames

                    def metadata_value(name, index=None):
                        value = ast[name] if name in names else np.ma.masked
                        if index is not None and np.ndim(value):
                            value = value[index]
                        return np.nan if np.ma.is_masked(value) else float(value)

                    window.update(ac_aperture_lower_mas=z+aperture_lo,
                                  ac_aperture_upper_mas=z+aperture_hi,
                                  dr4_ac_pixel=metadata_value('mu', ccd),
                                  dr4_ac_rate=metadata_value('ac_rate'),
                                  dr4_centroid_al=metadata_value('centroid_pos_al', ccd),
                                  dr4_calculated_ac=metadata_value('calculated_pos_ac', ccd),
                                  dr4_centroid_sigma=metadata_value('centroid_pos_error_al', ccd),
                                  dr4_used_by_agis=metadata_value('used_by_agis_al', ccd) == 1,
                                  dr4_nu_eff=metadata_value('nu_eff_used_in_astrometry'),
                                  dr4_ci_distance=metadata_value('source_dist_to_last_ci', ccd),
                                  dr4_astrometric_interval=(
                                      ((int(key[1]) >> 17) & 0x000003FFFFFFFFFF)
                                      * 204800e-9 / 21600. >= _ASTROMETRY_START_OBMT))
                    reason = f'native_aperture_ungated_{window_class}'
                windows.setdefault(key[0], []).append(window)
                record(key, 'accepted', reason, ccd)
            except (ValueError, TypeError, KeyError, IndexError) as exc:
                record(key, 'rejected', 'invalid_window_or_noise', ccd, exc)

    for key in astrometry.keys() - images.keys():
        if selected is None or key[0] == selected:
            record(key, 'missing', 'missing_epoch_image')
    if selected is not None and not any(key[0] == selected for key in images.keys() | astrometry.keys()):
        record((selected, None), 'missing', 'requested_source_absent')
    metadata = dict(schema=SCHEMA, final_dr4_validated=False, time_mode=time_mode,
                    noise_model='external_variance_provider' if variance_provider else noise_model,
                    sample_units='nominal_gain_electrons', background_subtracted=False,
                    independent_sample_errors_assumed=True,
                    calibration_covariance_included=False, empirical_lsf_validated=False,
                    background_uncertainty_included=False,
                    ac_background_area_pixels=12,
                    support=f'clean ungated {window_class.upper()} 1D AF2-9, homogeneous {al_samples} samples',
                    window_class=window_class, g_class=g_class, n_samples=al_samples,
                    requires_wide_acquisition_flag=True,
                    image_centroid_calibration_difference=True)
    if native_apertures:
        metadata.update(native_apertures=True, ac_background_area_pixels='per sample',
                        support=f'ungated {window_class.upper()} AF2-9 with released AC apertures')
    sources = {}
    if use_wc1_colour_lsf and windows:
        from gaiamock3plus.sample_fit.wc1_response import load_wc1_colour_lsf
        response = load_wc1_colour_lsf()
        if colours is not None and np.any((colours < response['nu'][0]) | (colours > response['nu'][-1])):
            raise ValueError('component colour is outside the empirical WC1 calibration support')
        metadata['lsf_shape_calibration_id'] = response['calibration_id']
    for sid, ww in windows.items():
        if any(w['ref'] != ww[0]['ref'] for w in ww):
            raise ValueError(f'inconsistent image reference point within source {sid}')
        take = lambda name: np.asarray([w[name] for w in ww])
        d = dict(x=take('x')[:, None, :], counts=take('counts')[:, None, :],
                 sigma=take('sigma')[:, None, :], t=take('t'), psi=take('psi'),
                 plx_factor=take('pf'), plx_factor_ac=take('pf_ac'),
                 fov=take('fov').astype(np.int8),
                 background=(take('background')[:, None, :] if native_apertures
                             else take('background')[:, None, None]),
                 nu=None if colours is None else tuple(colours), window='1d', n_samples=al_samples,
                 source_id=sid, transit_id=take('transit_id').astype(np.int64),
                 ccd_index=take('ccd_index').astype(np.int8),
                 ccd_row=take('ccd_row').astype(np.int8),
                 sample_pos_al=take('x')[:, 0], sample_pos_ac=take('z')[:, 0],
                 sample_ac_coordinates=take('z')[:, None, :], exposure_s=take('exposure'),
                 obs_time_tcb_ns=take('native_time_ns').astype(np.int64),
                 obs_time_bary_corr_ns=take('bary_corr_ns'),
                 native_geometry=[w['geometry'] for w in ww],
                 ra0=ww[0]['ref'][0], dec0=ww[0]['ref'][1],
                 metadata=dict(metadata), native_epoch_image=True,
                 adapter_outcomes=[o for o in outcomes if o['source_id'] == sid])
        if native_apertures:
            d.update(ac_aperture_lower_mas=take('ac_aperture_lower_mas')[:, None, :],
                     ac_aperture_upper_mas=take('ac_aperture_upper_mas')[:, None, :],
                     dr4_ac_pixel=take('dr4_ac_pixel'), dr4_ac_rate=take('dr4_ac_rate'),
                     dr4_centroid_al=take('dr4_centroid_al'), dr4_calculated_ac=take('dr4_calculated_ac'),
                     dr4_centroid_sigma=take('dr4_centroid_sigma'),
                     dr4_used_by_agis=take('dr4_used_by_agis'), dr4_nu_eff=take('dr4_nu_eff'),
                     dr4_ci_distance=take('dr4_ci_distance'),
                     dr4_astrometric_interval=take('dr4_astrometric_interval'))
        if use_wc1_colour_lsf:
            d['lsf_model'] = response
        if check_peak_centroid:
            d['peak_centroid_check'] = _peak_centroid_check(d, astrometry)
        sources[sid] = d
    return dict(sources=sources, outcomes=outcomes, metadata=metadata)


def epoch_image_from_dr4(image_rows, astrometry_rows, **kwargs):
    """Convenience wrapper for exactly one supported source; keep its ledger."""
    result = read_epoch_images(image_rows, astrometry_rows, **kwargs)
    if len(result['sources']) != 1:
        raise EpochImageSupportError(
            f'expected one supported source, found {len(result["sources"])}',
            result['outcomes'])
    return next(iter(result['sources'].values()))


def _datalink_tables(value):
    """Unwrap all returned tables without guessing at nested column geometry."""
    from astropy.table import Table
    if value is None:
        return []
    if isinstance(value, Table):
        return [value]
    if isinstance(value, Mapping):
        return [table for item in value.values() for table in _datalink_tables(item)]
    if isinstance(value, (list, tuple)):
        return [table for item in value for table in _datalink_tables(item)]
    if hasattr(value, 'iter_tables'):
        return [table for item in value.iter_tables() for table in _datalink_tables(item)]
    if hasattr(value, 'to_table'):
        table = value.to_table(use_names_over_ids=True)
        if isinstance(table, Table):
            return [table]
    raise ValueError(f'unrecognized DataLink response object: {type(value).__name__}')


# Distinguish the two draft products before merging any numeric columns.
# These signatures are not a substitute for the downstream native readers.
_DATALINK_SIGNATURES = {
    'EPOCH_IMAGE': {'af19_samples', 'n_samp_al', 'sample_pos_al'},
    'EPOCH_ASTROMETRY': {'centroid_pos_al', 'obs_time_tcb', 'obs_time_bary_corr'},
}
# Draft flat image vectors may have different lengths between transits
# (window class, CCD row, missing windows). Fixed per-CCD columns must agree.
_VARIABLE_IMAGE_COLUMNS = {'af19_samples', 'sm_samples', 'shape_af'}


def _as_variable_vectors(column, product):
    """Represent one native vector per row without padding or dropping masks."""
    from astropy.table import Column

    values = np.empty(len(column), dtype=object)
    for i, value in enumerate(column):
        if value is np.ma.masked:
            values[i] = value
            continue
        vector = np.ma.asarray(value)
        if vector.ndim != 1:
            raise ValueError(f'{product}.{column.name} must contain flat vectors')
        values[i] = np.ma.array(vector, mask=np.ma.getmaskarray(vector), copy=True)
    return Column(values, name=column.name, unit=column.unit,
                  description=column.description, meta=column.meta)


def fetch_epoch_product(source_id, retrieval_type, client=None):
    """Fetch one raw draft-native epoch product, with an explicit network call.

    client can supply Gaia.load_data for testing or an authenticated connection.
    Current Astroquery documents DATAMODEL_GAIA and DATAMODEL_STANDARD; only
    the former matches this native reader. Validate each shard's draft product
    signature and declared units before merging. Variable-width image columns
    stay as one vector per row; their values, order and masks are preserved.
    Table metadata records the request and check, not released-schema validation.
    Keep the original archive files for byte-for-byte provenance.
    See https://docs.astropy.org/projects/astroquery/en/latest/gaia/gaia.html.
    """
    sid = _identifier(source_id, 'source_id')
    if not isinstance(retrieval_type, str) or retrieval_type not in _DATALINK_SIGNATURES:
        raise ValueError('retrieval_type must be EPOCH_IMAGE or EPOCH_ASTROMETRY')
    if client is None:
        from astroquery.gaia import Gaia
        client = Gaia
    response = client.load_data(
        ids=[int(sid)], data_release='Gaia DR4', data_structure='DATAMODEL_GAIA',
        retrieval_type=retrieval_type, format='votable', verbose=False)
    tables = _datalink_tables(response)
    if not tables or not any(len(table) for table in tables):
        raise EpochProductMissing(f'empty {retrieval_type} response for source {sid}')
    names = set(tables[0].colnames)
    required = {'source_id', 'transit_id'} | _DATALINK_SIGNATURES[retrieval_type]
    missing = required - names
    if missing:
        raise ValueError(f'{retrieval_type} response lacks draft fields: {", ".join(sorted(missing))}')
    if any(set(table.colnames) != names for table in tables):
        raise ValueError(f'{retrieval_type} response tables have different columns')

    variable = sorted(
        name for name in _VARIABLE_IMAGE_COLUMNS & names
        if retrieval_type == 'EPOCH_IMAGE'
        and len({table[name].shape[1:] for table in tables}) > 1)

    prepared = []
    declared_units = {}
    for table in tables:
        # vstack can otherwise replace an earlier shard's unit with the last
        # declaration without scaling values. Unitless native fields retain
        # the same draft assumptions as the direct readers.
        if retrieval_type == 'EPOCH_IMAGE':
            table = _released_image_table(table)
        _validate_declared_units(table, retrieval_type)
        for name in table.colnames:
            unit = getattr(table[name], 'unit', None)
            if unit is not None:
                previous = declared_units.setdefault(name, unit)
                if unit != previous:
                    raise ValueError(f'{retrieval_type}.{name} has conflicting units: {previous} and {unit}')
        copy = table.copy(copy_data=False)
        for name in variable:
            copy.replace_column(name, _as_variable_vectors(table[name], retrieval_type))
        for name in ('source_id', 'transit_id'):
            copy[name] = np.array([_identifier(v, name) for v in table[name]], dtype=np.int64)
        if np.any(copy['source_id'] != sid):
            raise ValueError(f'{retrieval_type} response contains an unexpected source_id')
        prepared.append(copy)
    from astropy.table import vstack
    result = vstack(prepared, join_type='exact', metadata_conflicts='silent')
    _index(result, retrieval_type)
    result.meta['gaiamock3plus_datalink'] = dict(
        source_id=int(sid), retrieval_type=retrieval_type, requested_release='Gaia DR4',
        data_structure='DATAMODEL_GAIA', checked_against=SCHEMA,
        shard_rows=[len(table) for table in tables], final_dr4_validated=False)
    return result


def fetch_epoch_products(source_id, client=None):
    """Explicitly fetch raw image and astrometry tables for one exact source ID.

    Returns image_rows and astrometry_rows for read_epoch_images. This function
    makes network requests only when invoked; importing the module is read-only.
    Sample errors, exposure assumptions and supported-window checks still belong
    to the reader's explicit inputs. No cache or geometry conversion is applied.
    """
    sid = _identifier(source_id, 'source_id')
    if client is None:
        from astroquery.gaia import Gaia
        client = Gaia
    return dict(image_rows=fetch_epoch_product(sid, 'EPOCH_IMAGE', client=client),
                astrometry_rows=fetch_epoch_product(sid, 'EPOCH_ASTROMETRY', client=client))
