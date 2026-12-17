# Fit a resolved pair (experimental)

For one set of epoch positions, [fit one star with a nearby companion](#fit-one-star-with-a-nearby-companion).

Use the pair fit below for two separately measured sources. It searches for one photocenter orbit on either star. It does not establish that the pair is bound. It does not infer a companion mass. Treat the light correction and higher derivatives as experimental.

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

## Start with two Gaia DR4 IDs

You need the **target's epoch astrometry**. Epoch photometry alone gives brightness over time. You only need catalog information for the neighbor.

[Install gaiamock3+](../README.md#install). From the repository root, install the DR4 calibration and archive client in the same environment.

```sh
python -m pip install astroquery "git+https://github.com/kareemelbadry/gaiamock.git@203148372d6394588c9ae25aa9cb19416e0eb7bd"
```

Replace `TARGET_ID` and `NEIGHBOR_ID` with the two DR4 source IDs. Put the star whose orbit you want first.

```sh
python examples/fit_neighbor.py TARGET_ID NEIGHBOR_ID
```

If you already have the target's standard Gaia `EPOCH_ASTROMETRY` VOTable, use

```sh
python examples/fit_neighbor.py TARGET_ID NEIGHBOR_ID --epochs epochs.xml
```

The [script](../examples/fit_neighbor.py) requests missing files from the ESA Gaia archive. This requires access to the DR4 products. For an offline fit, also supply `--catalog stars.csv` with both DR4 `gaia_source` rows. Keep the integer IDs intact. Both stars need `ra`, `dec`, `pmra`, `pmdec`, `parallax` and `phot_g_mean_mag`. Include the target's `bp_rp`, `tentative_parallax_bias`, effective wavenumber and radial velocity columns when available.

Compare the two periods and reduced χ² values. Open `neighbor.png` to inspect the predicted shift and residuals. Both fits use the same retained single-peak visits. The shift comes from the catalog geometry. For a correction measured from CCD images, [supply your own shifts](#use-your-own-shifts).

## Fit one star with a nearby companion

Gaia sees the pair from a different angle on each visit. Light from the neighbor can shift the measured position in either direction. Supply one predicted shift per transit. At every trial period, gaiamock3+ fits the orbit and **one scale factor** for all the shifts.

[Install gaiamock3+](../README.md#install) and the [DR4 calibration](#search-standard-dr4-transits). From the repository root, try the [simulated example](../examples/neighbor_orbit.py).

```sh
python examples/neighbor_orbit.py
```

The simulation adds a 620-day orbit and a shift with scale 0.8. The fit recovers about 620 days and a scale of 0.78. Reduced χ² falls from 15.93 to 0.96 on the same 90 transits. Open `neighbor.png` to see the fitted shift and the remaining residuals. The simulation uses a simple function of scan angle to illustrate the fit.

### Use your own shifts

Use one row per standard single-peak transit. The CSV header is

```csv
transit_id,t_ast_yr,psi,plx_factor,ast_obs,ast_err,shift_mas
```

Use the [Gaia units](../examples/README.md) and the **formal** uncertainty in mas. Keep the measured position unchanged. For example, if you fit each CCD window with one star and then two, use the one-star center minus the target center in the two-star fit. Average the signed differences in mas within each transit. The script starts with these shifts. It does not fit CCD images.

Replace the illustrative ID, G magnitude and BP−RP color with your values.

```sh
python examples/neighbor_orbit.py transits.csv --source-id 123 --g 15.0 --bp-rp 1.0
```

Pass `--bias-mas` if you have the catalog parallax bias. This example assumes G ≥ 6 and negligible perspective acceleration. For bright stars or appreciable perspective acceleration, use the [full call](#search-standard-dr4-transits).

The left panel adds the fitted shift back to the final residual. The line shows the fitted scale. A few visits can determine the slope. Check those windows before interpreting a change in period or mass. The fit treats the shape of the shift as fixed.

### Use a catalog neighbor

You only need epoch astrometry for the target. Use the catalog to predict how the neighbor shifts the target at each scan angle. The [resolved notebook](../resolved.ipynb) shows a real example with multiple peaks and a different uncertainty model.

## Search standard DR4 transits

Use `fit_dr4` for one star with formal transit errors. It fits the orbit and the neighbor’s effect on the measured position at each trial period. It also tests for a color-dependent offset between Gaia’s two telescopes.

Install the [gaiamock revision used for this comparison](https://github.com/kareemelbadry/gaiamock/commit/203148372d6394588c9ae25aa9cb19416e0eb7bd) alongside gaiamock3+.

```sh
python -m pip install "git+https://github.com/kareemelbadry/gaiamock.git@203148372d6394588c9ae25aa9cb19416e0eb7bd"
```

Start with the target’s standard Gaia epoch astrometry table `table` and its catalog row `star` as a dictionary. Use the original integer IDs. Supply the neighbor's offsets east and north at J2017.5 in mas and relative proper motions in mas/yr. Take neighbor minus target. Include cos δ in the east offset. Use the parallax difference in mas if known. Setting it to zero assumes equal parallaxes in the shift model.

```python
from gaiamock.dr4 import reduce_epoch_astrometry, perspective_inputs
from gaiamock3plus import ALData, resolved_pull
from gaiamock3plus.dr4 import fit_dr4

g = star["phot_g_mean_mag"]
ep = reduce_epoch_astrometry(table, gate4=g < 6)
data = ALData(ep["t_ast_yr"], ep["psi"], ep["plx_factor"], ep["ast_obs"], ep["ast_err"])
shifts = resolved_pull(
    data, ep["transit_id"], dra_mas=east, ddec_mas=north,
    dpmra=mu_e, dpmdec=mu_n, g_mag=g, neighbor_g_mag=neighbor_g,
    nu_eff=star.get("nu_eff_used_in_astrometry"), delta_parallax_mas=delta_plx,
)
fit = fit_dr4(
    ep["t_ast_yr"], ep["psi"], ep["plx_factor"], ep["ast_obs"],
    ep["ast_err"], ep["transit_id"],
    source_id=star["source_id"], g_mag=g, bp_rp=star.get("bp_rp"),
    parallax_bias_mas=star.get("tentative_parallax_bias"),
    perspective=perspective_inputs(star), gate4=g < 6,
    pull_mas=shifts,
)
print(fit["period_days"], fit["a0_mas"], fit["reduced_chi2"])
print(fit["neighbor_delta_bic"], fit["checks"])
```

If you measured the shifts yourself, replace the `resolved_pull` call with `shifts = dict(zip(ep["transit_id"], shift_mas))`. Match the order of the transits first. For a star without a measured neighbor, omit `pull_mas` and print only `fit["checks"]` on the last line. The neighbor comparison is available only for a nonzero shift. Positive `neighbor_delta_bic` favors the neighbor model on the same retained visits.

Supply at least 20 single-peak transits spanning 12 visibility periods. The fit applies the empirical error scale once. It subtracts the parallax bias once when calculating the mass function. If the bias is missing, it uses the catalog median for similar stars and sets `bias_filled`. Pass `None` for missing values. A supplied zero disables the fallback.

A fit has 12 parameters plus one for each fitted shift. The telescope term enters when the absolute field score reaches 4. Check `mask` for rejected observations in the original row order. The search extends to 10,000 days. It starts at 1 day for a corrected five-parameter parallax above 2 mas with significance above 5, and at 10 days otherwise.

`screen_pass` marks candidates for inspection. Review fits with reduced χ² from 1.5 to 2 separately. Check the alternate period, scan window and parallax significance. For passing fits, `checks` reports how often the orbit predicts withheld visits better than the same model without an orbit. The four tests withhold each half of the time series and each half of the alternating visit groups. Check `split_fail` before interpreting `predict_wins`. Long periods get a posterior check. A mass function above one solar mass triggers a leave-one-group-out test.

For two measured stars, use `fit_resolved_pair(a, b, standard_bp_rp=(color_a, color_b))`. This interface still expects **calibrated** errors. Sort each star by time and use TCB years from J2017.5. Each star gets a separate field test in each fit. A good fit alone cannot establish which star hosts an orbit or whether its companion is dark.
