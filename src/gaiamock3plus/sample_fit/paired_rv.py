"""Profile simultaneous double-lined velocities with a free inner separation.

The Gaussian model is defined on the two original velocities at each epoch.
One free inner separation per pair can describe a perturbed inner orbit. In
this mode only an effective common zero point is identifiable per instrument.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar

from gaiamock3plus.gaiamock_orbits import _check_reference, _linear_fit, residual_quality
from gaiamock3plus.sample_fit.joint_rv import validate_rvs


class _PairedDesignRankError(ValueError):
    """The data cannot distinguish the supplied common-motion columns."""


class InsufficientPairedOrbitData(ValueError):
    """The retained epochs cannot constrain the requested orbit."""


def _require_unmasked(value, name):
    if np.any(getattr(value, 'mask', False)):
        raise ValueError(f'{name} contains masked values')
    return value


def _paired_float_array(value, name, unit=None):
    value = _require_unmasked(value, name)
    if unit is not None and getattr(value, 'unit', None) is not None:
        quantity = getattr(value, 'quantity', value)
        try:
            value = quantity.to_value(unit)
        except (AttributeError, ValueError, TypeError) as error:
            raise ValueError(f'{name} needs {unit or "dimensionless"} units') from error
    return np.asarray(value, float)


class PairedRVProfile:
    """An RV likelihood for simultaneous, clean, consistently ordered pairs.

    Supply ``rv_kms`` with shape (epoch, 2), a positive definite
    ``covariance_kms2`` for each epoch, and two ordered ``components`` labels.
    Include the existing RV timing, frame, calibration and source declarations
    and one instrument label per pair. A covariance block can contain either
    sign of correlation. Any additional known measurement variance belongs
    in that block. The model treats different epochs as independent.

    If available, ``epoch_components`` gives both stellar names in velocity
    and covariance order at every epoch. Every row must agree with
    ``components``. Supply ``covariance_provenance`` to identify how the
    blocks were obtained. These declarations do not verify stellar identities
    or validate a release's velocity extraction.
    """

    def __init__(self, rv, time_reference=None):
        required = ('t_day', 'rv_kms', 'covariance_kms2', 'components', 'instrument',
                    'time_scale', 'reference_epoch_jd')
        missing = [key for key in required if key not in rv]
        if missing:
            raise ValueError('paired velocities require ' + ', '.join(missing))
        velocities = _paired_float_array(rv['rv_kms'], 'rv_kms', 'km / s')
        covariance = _paired_float_array(rv['covariance_kms2'], 'covariance_kms2', 'km2 / s2')
        labels = _require_unmasked(rv['components'], 'components')
        components = tuple(labels) if isinstance(labels, (list, tuple)) or (
            isinstance(labels, np.ndarray) and labels.ndim == 1) else ()
        if (velocities.ndim != 2 or velocities.shape[1] != 2 or not len(velocities)
                or not np.all(np.isfinite(velocities))):
            raise ValueError('paired rv_kms requires two finite velocities per epoch')
        if (len(components) != 2 or any(not isinstance(v, str) or not v.strip() for v in components)
                or components[0].strip() == components[1].strip()):
            raise ValueError('components must give two distinct, ordered component names')
        components = tuple(v.strip() for v in components)
        component_order = 'declared_fixed_order'
        if 'epoch_components' in rv:
            rows = np.asarray(_require_unmasked(rv['epoch_components'], 'epoch_components'), dtype=object)
            if rows.shape != velocities.shape:
                raise ValueError('epoch_components must give two ordered stellar labels per epoch')
            for i, names in enumerate(rows, start=1):
                labelled = tuple(name.strip() if isinstance(name, str) else None for name in names)
                if labelled != components:
                    raise ValueError(f'epoch_components row {i} disagrees with the declared stellar order')
            component_order = 'matched_epoch_labels'
        covariance_provenance = rv.get('covariance_provenance')
        if 'covariance_provenance' in rv:
            if not isinstance(covariance_provenance, str) or not covariance_provenance.strip():
                raise ValueError('covariance_provenance must describe the supplied velocity covariance')
            covariance_provenance = covariance_provenance.strip()
        if (covariance.shape != (len(velocities), 2, 2) or not np.all(np.isfinite(covariance))
                or not np.allclose(covariance, covariance.swapaxes(-1, -2), rtol=1e-12, atol=0.)):
            raise ValueError('supply one symmetric 2 by 2 covariance per pair')
        try:
            chol = np.linalg.cholesky(covariance)
        except np.linalg.LinAlgError as error:
            raise ValueError('paired covariance must be positive definite') from error
        instrument = np.asarray(_require_unmasked(rv['instrument'], 'instrument'), dtype=object)
        if instrument.shape != (len(velocities),) or any(
                not isinstance(label, str) or not label.strip() for label in instrument):
            raise ValueError('paired velocities require an instrument label for each epoch')
        if {'shared_error_kms', 'jitter_kms'} & rv.keys():
            raise ValueError('put per-epoch variance in the pair blocks and model cross-epoch terms separately')
        if time_reference is None:
            time_reference = {key: rv[key] for key in ('time_scale', 'reference_epoch_jd')}
        times = _paired_float_array(rv['t_day'], 't_day', 'd')
        declared = dict(rv, t_day=times, rv_kms=velocities[:, 0], sigma_kms=chol[:, 0, 0],
                        instrument=[label.strip() for label in instrument],
                        component=f'{components[0]} and {components[1]}')
        data = validate_rvs(declared, time_reference)
        self.time_days = data['t_day']
        self.time_reference = data['time_reference']
        self.components = components
        self.component_order = component_order
        self.covariance_provenance = covariance_provenance
        self.source = data['source']
        self.velocities = velocities
        self.cholesky = chol
        self.instrument = data['instrument']
        self.labels = data['labels']
        self.offset_design = np.eye(len(self.labels))[data['inverse']]
        # Relative velocity cancels any common outer motion. Test for resolved
        # changes within instruments before interpreting an estimated mass ratio.
        separation = velocities[:, 1] - velocities[:, 0]
        separation_error = np.linalg.norm(np.array([-1., 1.]) @ chol, axis=1)
        _, residual, rank, _ = _linear_fit(self.offset_design, separation, separation_error)
        self.separation_variation = residual_quality(float(residual @ residual), len(times), rank)


    def project(self, mass_fraction):
        """Common velocity and measurement error at a fixed beta = M2/(M1 + M2)."""
        beta = float(mass_fraction)
        if not np.isfinite(beta) or not 0. <= beta <= 1.:
            raise ValueError('mass fraction must be in [0, 1]')
        weights = np.array([1.-beta, beta])
        error = np.linalg.norm(weights @ self.cholesky, axis=1)
        return self.velocities @ weights, error

    def _grid_chi2(self, design, fractions):
        """Evaluate the same weighted column projection at each mass fraction."""
        # Limit temporary arrays for unusually long or multi-instrument series.
        if design.size * fractions.size > 1_000_000:
            scores = []
            for beta in fractions:
                _, residual, _, _ = _linear_fit(design, *self.project(beta))
                scores.append(residual @ residual)
            return np.asarray(scores)
        weights = np.column_stack((1.-fractions, fractions))
        sigma = np.linalg.norm(weights[:, None, None, :] @ self.cholesky, axis=-1)[..., 0]
        matrix = design / sigma[..., None]
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        matrix /= np.where(norms > 0., norms, 1.)
        u, singular, _ = np.linalg.svd(matrix, full_matrices=False)
        retained = (singular > 1e-10*singular[:, :1])[..., None]
        observed = ((weights @ self.velocities.T) / sigma)[..., None]
        projected = u.swapaxes(1, 2) @ observed
        residual = observed - u @ (projected * retained)
        return np.sum(residual**2, axis=(1, 2))

    def design(self, common_columns):
        if common_columns is None:
            return self.offset_design
        signal = _paired_float_array(common_columns, 'common_columns', '')
        if signal.ndim != 2 or signal.shape[0] != len(self.velocities) or not np.all(np.isfinite(signal)):
            raise ValueError('common_columns must be a finite matrix with one row per pair')
        return np.column_stack((self.offset_design, signal))

    def _phase_design(self, phase_basis, common_columns, labels):
        phase = _paired_float_array(phase_basis, 'phase_basis', '')
        if phase.shape != self.time_days.shape or not np.all(np.isfinite(phase)):
            raise ValueError('give one finite signed inner-phase value per velocity pair')
        if not set(self.instrument).issubset(labels):
            raise ValueError('all prediction instruments need fitted component offsets')
        offsets = self.instrument[:, None] == np.asarray(labels)
        shared = self.design(common_columns)[:, len(self.labels):]
        n_offsets = len(labels)
        n_columns = 2*n_offsets + shared.shape[1] + 2
        design = np.zeros((len(phase), 2, n_columns))
        design[:, 0, :n_offsets] = offsets
        design[:, 1, n_offsets:2*n_offsets] = offsets
        design[:, :, 2*n_offsets:-2] = shared[:, None, :]
        design[:, 0, -2] = phase
        design[:, 1, -1] = -phase
        return design

    def fit_phase_basis(self, phase_basis, common_columns=None, *, basis_provenance):
        """Fit both component offsets with an externally specified inner curve.

        Supply the dimensionless Keplerian RV basis at the pair dates, with
        positive values corresponding to recession of component 1. Component
        2 uses the opposite sign. Do not standardize the basis over the sample.
        The signed basis and any common-motion columns stay fixed. Coefficient
        covariance excludes timing and template uncertainty outside the pair
        blocks. With a curve estimated from these spectra, the result is
        conditional on that curve.

        The mass-ratio error is a first-order scale. It is withheld when
        either semiamplitude is within one of its own marginal standard
        deviations of zero.
        """
        if not isinstance(basis_provenance, str) or not basis_provenance.strip():
            raise ValueError('describe where the fixed inner-phase curve came from')
        design = self._phase_design(phase_basis, common_columns, self.labels)
        n_columns = design.shape[-1]
        if self.velocities.size <= n_columns:
            raise ValueError('too few pairs to fit separate offsets and the phase and common-motion columns')
        whitened_design = np.linalg.solve(self.cholesky, design).reshape(-1, n_columns)
        whitened_velocity = np.linalg.solve(self.cholesky, self.velocities[..., None]).ravel()
        coeff, residual, rank, covariance = _linear_fit(
            whitened_design, whitened_velocity, np.ones(len(whitened_velocity)), covariance=True)
        if rank != n_columns:
            raise _PairedDesignRankError('inner phase, component offsets and common-motion columns need full rank')
        amplitudes = coeff[-2:].copy()
        amplitude_covariance = covariance[-2:, -2:].copy()
        mass_ratio = ratio_error = mass_fraction = None
        status = 'nonphysical_amplitudes'
        if np.all(amplitudes > 0.):
            k1, k2 = amplitudes
            mass_ratio = float(k1 / k2)
            mass_fraction = float(k1 / (k1 + k2))
            gradient = np.array([1./k2, -mass_ratio/k2])
            amplitude_sign_resolved = np.all(amplitudes > np.sqrt(np.diag(amplitude_covariance)))
            status = 'fit' if amplitude_sign_resolved else 'amplitude_sign_unresolved'
            if amplitude_sign_resolved:
                ratio_error = float(np.sqrt(gradient @ amplitude_covariance @ gradient))
        n_offsets = len(self.labels)
        offsets = np.column_stack((coeff[:n_offsets], coeff[n_offsets:2*n_offsets]))
        chi2 = float(residual @ residual)
        quality = residual_quality(chi2, self.velocities.size, rank)
        if status == 'fit' and quality['excess_residuals']:
            status = 'fit_requires_review'
        return dict(status=status, chi2=chi2, degrees_of_freedom=self.velocities.size-rank,
                    residual_quality=quality,
                    component_offsets_kms=dict(zip(self.labels, offsets)),
                    conditional_linear_covariance=covariance, coefficients=coeff,
                    common_coefficients=coeff[2*n_offsets:-2], semiamplitudes_kms=amplitudes,
                    conditional_semiamplitude_covariance_kms2=amplitude_covariance,
                    mass_ratio=mass_ratio, mass_fraction=mass_fraction,
                    conditional_mass_ratio_sigma=ratio_error, predicted_component_rvs_kms=design @ coeff,
                    basis_provenance=basis_provenance.strip(), components=self.components,
                    instrument_labels=tuple(self.labels), time_reference=self.time_reference)

    def predict_phase_basis(self, fit, phase_basis, common_columns=None, *, covariance=False):
        """Predict two velocities from a fixed phase curve at these pair dates.

        Use the fitted scaling and order of the common-motion columns.
        Optional covariance gives uncertainty of the predicted mean in flattened
        epoch and component order. Add the independent measurement covariance
        when scoring new data.
        """
        _check_reference(fit['time_reference'], self.time_reference)
        if fit['components'] != self.components:
            raise ValueError('prediction components must match fitted component order')
        design = self._phase_design(phase_basis, common_columns, fit['instrument_labels'])
        if design.shape[-1] != len(fit['coefficients']):
            raise ValueError('prediction common-motion columns must match the fit')
        result = dict(predicted_component_rvs_kms=design @ fit['coefficients'])
        if covariance:
            matrix = design.reshape(-1, design.shape[-1])
            result['conditional_mean_covariance_kms2'] = matrix @ fit['conditional_linear_covariance'] @ matrix.T
        return result

    def fit(self, common_columns=None, *, mass_fraction=None):
        """Fit offset and common-motion columns with a fixed or fitted mass fraction.

        Columns may describe a specified circular or Keplerian time basis
        or a linear trend expressed in a fixed unit such as years. Supply
        scaled numeric or explicitly dimensionless columns. The result gives
        a conditional fit at that basis or a constant per instrument.

        A single residual per epoch is the exact profile of the original
        pair likelihood over the unknown inner separation. The original
        measurement covariance is fixed. The profile has no additional
        log-variance term in beta.
        """
        design = self.design(common_columns)
        if design.shape[1] + int(mass_fraction is None) >= len(design):
            raise ValueError('too few pairs for the specified model and instrument offsets')

        def evaluate(beta, covariance=False):
            observed, error = self.project(beta)
            return _linear_fit(design, observed, error, covariance=covariance)

        def chi_square(beta):
            _, res, _, _ = evaluate(beta)
            return float(res @ res)

        fitted = mass_fraction is None
        flat = False
        if fitted:
            grid = np.linspace(0., 1., 33)
            scores = self._grid_chi2(design, grid)
            flat = np.ptp(scores) <= 1e-10 * max(1., np.min(scores))
            if flat:
                mass_fraction = .5
            else:
                candidates = list(zip(scores, grid))
                intervals = [(grid[0], grid[1]), (grid[-2], grid[-1])]
                for i in range(1, len(grid)-1):
                    neighbors = scores[i-1], scores[i+1]
                    if scores[i] <= min(neighbors) and scores[i] < max(neighbors):
                        intervals.append((grid[i-1], grid[i+1]))
                for bounds in intervals:
                    local = minimize_scalar(chi_square, bounds=bounds,
                                            method='bounded', options={'xatol': 1e-11})
                    if local.success:
                        candidates.append((local.fun, local.x))
                _, mass_fraction = min(candidates)
        else:
            grid = np.array([float(mass_fraction)])
            scores = np.array([chi_square(mass_fraction)])
        beta = float(mass_fraction)
        coefficients, residual, rank, covariance = evaluate(beta, covariance=True)
        if rank != design.shape[1]:
            raise _PairedDesignRankError('paired common-motion columns and instrument offsets need full rank')
        prediction = design @ coefficients
        observed, error = self.project(beta)
        boundary = beta <= 1e-6 or beta >= 1.-1e-6
        status = 'fixed' if not fitted else 'unidentified' if flat else 'boundary' if boundary else 'fitted'
        mass_ratio = beta / (1. - beta) if 0. < beta < 1. and not flat else None
        if status == 'fitted' and not self.separation_variation['excess_residuals']:
            status = 'separation_variation_unresolved'
        if status in ('boundary', 'separation_variation_unresolved'):
            mass_ratio = None
        minimum = float(residual @ residual)
        endpoint_delta = np.maximum(0., scores[[0, -1]] - minimum) if fitted else None
        return dict(mass_fraction=beta, reported_mass_fraction=beta if status in ('fitted','fixed') else None,
                    mass_ratio=mass_ratio, chi2=minimum, separation_variation=self.separation_variation,
                    n_pairs=len(observed), rank=rank, coefficients=coefficients,
                    n_profiled_inner_velocities=len(observed),
                    degrees_of_freedom=len(observed)-rank-int(fitted and not flat),
                    conditional_linear_covariance=covariance, mass_fraction_grid=grid,
                    chi2_grid=scores, effective_offsets_kms=dict(zip(self.labels, coefficients[:len(self.labels)])),
                    at_mass_fraction_boundary=boundary, mass_fraction_status=status,
                    mass_fraction_endpoint_delta_chi2=endpoint_delta,
                    barycenter_kms=observed, barycenter_conditional_sigma_kms=error,
                    predicted_common_kms=prediction)
