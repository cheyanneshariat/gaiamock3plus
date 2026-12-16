# Which orbit survives a change in the model?

A period that wins for a single Keplerian can lose once the fit includes
acceleration. A nearby star can change the ranking too. Refit the orbit
in every candidate period range. Keep the observations and uncertainties
fixed across comparisons.

## Unresolved target

Start with an `ALData` object called `data` with calibrated uncertainties.
Use the [input conventions](../examples/README.md). This example tests two
illustrative period ranges. Reserve complete groups of visits for prediction.
Here the last year is reserved, assuming no group straddles the boundary.

```python
import gaiamock3plus as gm

windows = [(75, 90), (220, 260)]  # days
late = data.t_ast_yr > data.t_ast_yr.max() - 1
rows = gm.compare_periods(data, windows, holdout=late)
for row in rows:
    fit = row["fit"]
    if fit is None:
        print(row["period_bounds"], row["motion_order"], row["status"])
        continue
    print(row["motion_order"], fit.orbits[0].period_days, fit.bic,
          row["test_chi2_al"], row["n_test_al"], fit.boundary_parameters)
```

Orders 1, 2 and 3 fit proper motion, then add acceleration, then jerk.
All include parallax and one orbit. Smaller BIC favors a model on the
training data. Smaller withheld χ² means better predictions for those
same excluded scans. The scores answer different questions. Check
`period_assessment` and repeat with other time and scan-angle splits.
Use `scan_harmonics=(3, 5)` to fit the same additional scan terms in every
model. Choose windows and calibration independently of held-out data
for a blind prediction test. A window selected on all visits gives only a
conditional check.

## Resolved target

For two measured stars follow the [pair example](resolved.md) to build
`a` and `b`. Give the position of B relative to A at their common epoch
in mas, including the cosine of declination in the east component.
Relative proper motions are in mas/yr. Supply the actual transit IDs.
Each template uses its own star's scan history.

```python
a1, b1 = gm.pair_templates(
    a, b, dra_mas=dx, ddec_mas=dy, dpmra=vx, dpmdec=vy,
    g_first=ga, g_second=gb, nu_first=nua, nu_second=nub,
)
pair = gm.fit_resolved_pair(a1, b1)
for star in (a1, b1):
    t = star.data.t_ast_yr
    for row in gm.compare_periods(star, windows, holdout=t > t.max() - 1):
        print(star.source_id, row["period_bounds"], row["motion_order"],
              row["neighbor"], row["bic"], row["test_chi2_al"])
```

The helper reverses the relative offsets, motion and optional differential
parallax for B. The latter changes only the along-scan projection. A
nonzero training template adds a parallel fit with one free signed
`neighbor_amplitude`. A missing or zero template gives only the ordinary
fits. Compare scores within each star. Use the pair fit to assess host
assignment. A successful light correction alone cannot establish a bound pair.

## Velocities and component masses

To include clean single-lined velocities, pass `rv=rv` and
`rv_host=rv["component"]` after verifying the host independently.
For resolved targets the component must identify the target by exact Gaia ID.
Use days from the same reference epoch, km/s and the package's clean RV
provenance fields. RVs stay in training. The default fits no RV trend.
Repeat with `rv_trend_order=1` or `2` for linear or quadratic drift.
The astrometric and spectroscopic trends are independent polynomial terms.

For a successful joint OrbitFit with one or two orbits, supply the primary
mass in solar units and the corrected parallax in mas.

```python
masses = gm.component_masses(fit, primary_mass_msun=m1,
                             parallax_corrected_mas=plx)
print(masses["m1_msun"], masses["m2_msun"], masses["m3_msun"])
for orbit in masses["orbits"]:
    print(orbit["period_days"], orbit["k_kms"], orbit["k_phot_kms"])
```

Orbit 1 has the shorter period. Its RV amplitude must trace the primary.
For orbit 2 the reference mass is M1 + M2 and the RV amplitude must trace
the inner barycenter. The calculation uses the fitted inclinations and
the single-lined mass function. A one-orbit fit returns `None` for M3
even with acceleration. A mass from acceleration needs a separation
constraint and assumptions about projection.

Compare the fitted RV amplitude with the amplitude predicted if the
photocenter followed the measured star. A discrepancy can arise from
companion light, blended velocities, a wrong period or a wrong host.
The returned point estimates do not propagate uncertainties or verify
these assumptions. See [synthetic tests](../tests/test_companion_diagnostics.py)
for runnable inputs.
