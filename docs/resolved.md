# Fit a resolved pair (experimental)

Use this interface for two separately measured sources. It searches for one photocenter orbit on either star. It does not establish that the pair is bound. It does not infer a companion mass. Treat the light correction and higher derivatives as experimental.

## Inputs

Use one measured along-scan position per retained transit. Supply years from a common reference epoch, scan angle in radians, dimensionless parallax factor, position in mas and final uncertainty in mas. Use the same scan convention as GaiaMock. Apply the magnitude and color error calibration once before fitting. Record its version and check missing colors separately. Only single-peak unblended visits have been tested here. Record which visits you exclude and why. Do not remove outliers in response to the fit.

A minimal call with existing ALData objects looks like this.

```python
from gaiamock3plus import ResolvedComponent, fit_resolved_pair, resolved_pull

a = ResolvedComponent(id_a, transits_a, data_a)
b = ResolvedComponent(id_b, transits_b, data_b)
result = fit_resolved_pair(a, b)
for split in ("full", "interleaved", "late"):
    r = result[split]
    print(split, r["host"], r["red"], r["test_rms"], r["null_rms"], r["failures"])
print(result["flags"])
```

For the optional light correction supply a template for each component. Compute offsets from the target to the other star at the reference epoch. Include the cosine of declination in the east offset. Use the target's effective wavenumber in inverse microns. Reverse the geometry and swap magnitudes for the other star.

```python
from dataclasses import replace

def add_light(star, east, north, mu_e, mu_n, g, other_g, nu):
    shifts = resolved_pull(star.data, star.transit_id, dra_mas=east,
        ddec_mas=north, dpmra=mu_e, dpmdec=mu_n, g_mag=g,
        neighbor_g_mag=other_g, nu_eff=nu)
    return replace(star, pull_mas=shifts)

a1 = add_light(a, dx, dy, vx, vy, ga, gb, nua)
b1 = add_light(b, -dx, -dy, -vx, -vy, gb, ga, nub)
trial = fit_resolved_pair(a1, b1)
```

Offsets are in mas and relative proper motions in mas/yr. Use exact DR4 transit IDs for field selection. The prediction uses the existing GaiaMock DR4 window tables. The support of the WC1 calibration is limited. Other regimes use the diffraction approximation. A brighter neighbor can exceed the flux-ratio grid. A fitted signed amplitude cannot correct an incorrect profile shape. The template ignores orbital displacement. By default it neglects relative parallax in the image geometry. An optional differential parallax in mas changes only its along-scan projection. Separate parallaxes remain available in the astrometric fit.

## Interpretation

The native search requires the repository's compiled library. The default range is 10–4000 days with eccentricity at most 0.95. Each star has its own position and proper motion. Both shared and separate parallaxes compete. B parameters are differences from A in the linear design. Each nonzero light column is divided by its maximum absolute training value. Its fitted coefficient is in mas. Templates are optional. Omitting them removes light models from the comparison.

The default tests linear motion and independent constant accelerations without an orbit. Orbital solutions use linear baseline motion. Set `orbit_motion_order=2` to require independent accelerations in both stars' orbital fits. Order 3 also includes jerk for both stars and adds a cubic no-orbit control. Each call selects independently. Compare the orders as sensitivity tests. The returned model can be a no-orbit fit.

All alternatives use identical visits and independent Gaussian errors. Select the fewest parameters within 10 BIC of the best fit. Break ties with BIC. The search is finite. The fit covariance conditions on the nonlinear elements. The full reduced chi-square divides the weighted residual sum of squares by the number of fitted transits minus all fitted parameters. The implementation verifies masks and residual sums. The fit arrays preserve the input order of A followed by B.

Group both stars together by time. Start another group after a gap longer than 12 hours. Repeat selection after withholding every fifth group and after withholding roughly the last fifth. Test RMS is the square root of the mean squared residual divided pointwise by the fixed uncertainty before squaring. No fitted parameter count is subtracted on unseen visits. The two tests can overlap. Inspect the prediction of the independently selected no-orbit model and the model without light on those same visits. Each star has its own RMS too. The full component values are training RMS.

Require 20 visits per component before splitting. Failed comparisons and insufficient training visits are flagged. A missing fit has no physical interpretation. Review concentrated light when a single group carries over 90% of the squared uncertainty-weighted template. This measures template concentration before projection against the other columns. Also inspect periods near one year, bounds, host changes, period changes of 10% or more, reduced chi-square above the 1.5 threshold and component RMS at or above 1.5. These checks are diagnostic. Empty flags do not establish a detection or a calibrated false-positive probability. See tests/test_resolved.py for reproducible synthetic inputs.

For an exploratory comparison set `orbit_motion_order="all"`. This repeats all three orbital orders and all three no-orbit orders in the same selection on every split. The selected order is in `selected_order`. The BIC keys give the model or exact host ID, separate parallax switch, light switch and order. On withheld visits `host_gain` gives the mean decrease in squared normalized residual on the selected host relative to the selected no-orbit control. A positive value alone is weak evidence. The geometry of the optional light template still follows linear relative motion at every order.

### Predicting withheld visits

Each split also reports `prediction` and `null_prediction` when the local fit has a usable Jacobian. These leave the fit, quoted errors, original flags and raw RMS unchanged. With training and test Jacobians J and H divided by the fixed epoch errors, the linearized predictive covariance in error units is C = I + H (Jᵀ J)⁻¹ Hᵀ. The RMS is the square root of zᵀ C⁻¹ z divided by the number of test points inside the square root. The Gaussian negative log density per test point includes the log determinant penalty. Smaller values are better. Compare on identical test rows. This local approximation misses period aliases, nonlinearity, uncertainty in the template and correlated measurement noise. It cannot certify a detection. A missing value means no test rows or an unsupported or poorly conditioned fit.

### Experimental single-host CCD response

Use `fit_ccd_response` to compare catalog and image-based corrections for one target. Supply the original measured positions and calibrated uncertainties as a ResolvedComponent. Keep the same transit IDs and the same training mask throughout the comparison.

```python
from gaiamock3plus import fit_ccd_response
result = fit_ccd_response(host, separation_al_by_transit,
                          measured_mas=single_minus_double,
                          simulated_mas=synthetic_offset)
print(result["model"], result["red"], result["skipped"])
```

Use signed AL separations in mas. The measured term is the single-source centroid minus the two-source primary centroid on the same window. The simulated term is the displacement measured on a noiseless two-source scene by a single-source fit. Missing template entries revert to the catalog estimate. The core term multiplies the catalog template by a Gaussian with width 150 mas in projected AL separation. Scales come from training visits only.

The function keeps the original AL measurements and masks. It reports the simplest model within 10 BIC of the minimum, the original catalog comparison, and the no-orbit comparison. Model order zero denotes the orbital alternative. Orders one through three describe linear, accelerated and cubic motion without an orbit. This is an experimental comparison on a single component. Do not treat its BIC as a false-alarm probability. Independent predictions require image templates estimated without the held-out visits. Never pass raw companion-contaminated pixels as corrected positions.
