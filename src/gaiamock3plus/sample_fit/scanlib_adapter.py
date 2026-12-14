"""Optional scanlib scene proposals from one-dimensional GaiaMock samples."""
from __future__ import annotations

import numpy as np

from gaiamock3plus import gaiamock_samples as gs


SCANLIB_REVISION = '18127f32810b5b01bee290b797feabbd5695863b'


def sample_grids(data, primary_al_mas):
    """Return local first-sample grids and their offsets from a primary track.

    The native x coordinate is the center of each sample in mas. Subtract its
    first sample once. Add eta0 to a scanlib position to get an offset from
    the primary. No half-pixel adjustment is required.
    """
    gs._validate_windows(data)
    if data.get('window', '1d') != '1d':
        raise ValueError('scanlib proposals require 1D windows')
    x = np.asarray(data['x'], float)
    primary = np.asarray(primary_al_mas, float)
    if primary.shape != (len(x),) or not np.all(np.isfinite(primary)):
        raise ValueError('supply one primary AL position in mas per epoch')
    return x-x[..., :1], x[..., 0]-primary[:, None]


def _instrument(grid, model, color, field, margins, resolution_mas, instrument):
    def profile(delta):
        return gs._model_profile_fov(model, delta, 0., color, None, field)

    def derivative(delta):
        step = .02  # mas, derivative with respect to a source shift
        return (profile(delta-step)-profile(delta+step))/(2*step)

    trial = np.linspace(grid[0], grid[-1], 8*(len(grid)-1)+1)
    return instrument(grid, trial, profile, derivative, resolution_mas, margins=margins)


def propose_scanlib_scenes(data, primary_id, primary_color, *, primary_al_mas,
                           margins, max_neighbors=2, resolution_mas=100.,
                           half_size_mas=300., grid_step_mas=4., origin_zone_mas=20.,
                           revision=SCANLIB_REVISION):
    """Return a nested list of source-count starts using public scanlib routines.

    Install scanlib separately at `SCANLIB_REVISION`. The revision argument
    records the supplied checkout identity. Proposal search uses one
    supplied color in each window's field and a supplied primary track
    in the native tangent plane. The original pixel likelihood subsequently
    fits the reference star and each proposed neighbor freely. The caller
    can supply component colors before that fit if they are available.

    The fixed background estimate and supplied per-window margins are used
    only in scanlib reduction. These thresholds, peaks and motion residuals
    carry no detection probability. Proposed position, proper motion and
    differential parallax use the data's native epoch. The full original
    likelihood may reject any proposed count. Every run supplies an isolated
    scene and records each attempted map peak.
    """
    from scanlib import Instrument
    from scanlib.dynamics import fit_motion, fit_motion_robust
    from scanlib.reduction import delivery_mask, ladder_window, sigma_eta
    from scanlib.search import next_peak

    margins = np.asarray(margins, float)
    if (margins.ndim != 1 or not len(margins) or not np.all(np.isfinite(margins))
            or np.any(margins <= 0) or not isinstance(max_neighbors, int)
            or max_neighbors < 1 or not np.isfinite(primary_color) or primary_color <= 0):
        raise ValueError('supply positive color, margins and a positive max_neighbors')
    if min(resolution_mas, half_size_mas, grid_step_mas, origin_zone_mas) <= 0:
        raise ValueError('proposal geometry parameters must be positive in mas')
    model = data.get('lsf_model')
    if model is None:
        raise ValueError('scanlib proposals require an explicit native reference LSF')
    if 'background' not in data:
        raise ValueError('scanlib reduction requires a supplied background estimate')
    grid, offset = sample_grids(data, primary_al_mas)
    counts = np.asarray(data['counts'], float)
    y = counts-np.broadcast_to(data['background'], counts.shape)
    sigma = np.asarray(data['sigma'], float)
    fields = data.get('fov', np.ones(len(grid), dtype=int))
    detections, windows, instruments = [], [], {}
    for i, ccd in np.ndindex(grid.shape[:2]):
        local, eta0, field = grid[i, ccd], offset[i, ccd], int(fields[i])
        if not np.allclose(np.diff(local), gs.PIX, rtol=0, atol=.1):
            raise ValueError('scanlib adapter requires the native AL pitch in mas')
        key = field, tuple(np.round(local, 8))
        if key not in instruments:
            instruments[key] = _instrument(local, model, primary_color, field, margins,
                                           resolution_mas, Instrument)
        inst = instruments[key]
        eta, flux, order, diagnostic = ladder_window(y[i, ccd], inst, sigma[i, ccd],
                                                      k_max=len(margins)+1)
        keep = delivery_mask(eta, origin=-eta0)
        windows.append(dict(epoch_index=i, ccd_axis_index=ccd, order=order,
                            eta_mas=eta+eta0, flux=flux, diagnostic=diagnostic))
        if np.any(keep):
            errors = sigma_eta(eta, flux, inst, sigma[i, ccd])
            primary_flux = flux[~keep][0]
            for j in np.flatnonzero(keep & np.isfinite(errors) & (errors > 0)):
                if primary_flux > 0 and flux[j] > 0:
                    detections.append((i, ccd, eta[j]+eta0, errors[j], flux[j]/primary_flux))

    common = dict(origin='scanlib_same_windows', revision=revision, likelihood='proposal_only',
                  primary_color_assumed_for_all_proposal_profiles=float(primary_color))
    if data.get('transit_id') is not None:
        common['transit_ids'] = tuple(map(str, np.unique(data['transit_id'])))
    proposals = [dict(label='scanlib_1_source', source_ids=[primary_id],
                      nu=[primary_color], mean=[], provenance=common)]
    peaks, rows = [], []
    if detections:
        array = np.asarray(detections, float)
        epoch = array[:, 0].astype(int)
        psi, time, pf = (np.asarray(data[k])[epoch] for k in ('psi', 't', 'plx_factor'))
        visits = np.asarray(data.get('transit_id', np.arange(len(grid))))[epoch]
        eta, error, ratio = array[:, 2:].T
        unassigned = np.arange(len(eta))
        for j in range(max_neighbors):
            if len(np.unique(visits[unassigned])) < 3:
                break
            found = next_peak(psi[unassigned], eta[unassigned], error[unassigned],
                              half_size=half_size_mas, step=grid_step_mas, origin_zone=origin_zone_mas)
            if found is None:
                break
            peak, width, keep = found
            indices = unassigned[keep]
            record = dict(peak_mas=peak, width_mas=width, detection_indices=indices,
                          n_visits=len(np.unique(visits[indices])))
            peaks.append(record)
            if record['n_visits'] < 3:
                record['status'] = 'too_few_consistent_visits'
                break
            theta = np.r_[peak, [0., 0., 0.]]
            record['status'] = 'position_only_start'
            if record['n_visits'] >= 6:
                args = tuple(arr[indices] for arr in (psi, time, eta, error, pf))
                try:
                    theta, _, _, _ = fit_motion_robust(*args, parallax=True)
                    record['status'] = 'robust_motion_start'
                except ValueError:
                    try:
                        theta, _, _ = fit_motion(*args, parallax=True)
                        record['status'] = 'linear_motion_start'
                    except ValueError as exc:
                        record['motion_failure'] = str(exc)
            rows.append(np.r_[theta, np.log10(np.median(ratio[indices]))])
            ids = [primary_id]+[f'scanlib_candidate_{k+1}' for k in range(j+1)]
            proposals.append(dict(label=f'scanlib_{j+2}_sources', source_ids=ids,
                                  nu=[primary_color]*len(ids), mean=np.asarray(rows),
                                  provenance=common))
            unassigned = unassigned[~keep]
    return dict(proposals=proposals, peaks=peaks, windows=windows, detections=detections,
                origin_mas=offset, revision=revision, independent_measurement=False)
