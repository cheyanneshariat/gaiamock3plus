# Checking a second astrometric orbit

Start with the [unresolved tutorial](../unresolved.ipynb). A second orbit can lower the fit residuals even when it predicts the next visits poorly. Check the periods, photocenter amplitudes and predictions separately.

## Screen a catalog

Use the five [epoch arrays](../examples/README.md) in the original transit order. Supply the empirical error factor once. Use `k=1` for errors that have already been scaled.

```python
import gaiamock3plus as gm

def check_source(epoch, k, template=None):
    screen = gm.screen_unresolved(epoch, k=k, template=template)
    if screen["status"] != "needs_cascade":
        return screen, None
    result = gm.run_cascade(
        epoch, k=k, template=template, supplementary=True, all_folds=True,
        outer=False, return_fits=True,
    )
    return screen, result
```

The optional screen stops at reduced χ² ≤ 1.3 for steady motion or one orbit. Record both outcomes and any failures in the parent table. A failed search is never evidence of a quiet star. The screen can miss low-amplitude second signals. Use injections with the same selection and noise before estimating an occurrence rate.

The primary cut on the extended fit remains reduced χ² < 1.5. The supplementary flag identifies fits from 1.5 inclusive to 2 exclusive that passed both initial residual cuts. It extends prediction checks without changing `thresholds_pass`. Inspect `selected`, `bic_gain` and `keep` separately. Acceleration and higher derivatives can also qualify as a second signal.

## Compare with and without a calibration term

Supply `template` only if you have an independently calibrated along-scan shift in mas for each transit. Match by integer transit ID before calling the fitter. The package does not supply a field calibration map. Avoid subtracting a correction that is already present in the data.

The fitter groups consecutive observations separated by at most 0.3 days. It removes each group's weighted mean from the template, projects out the five astrometric parameters and computes a signed significance. With at least 20 visits and absolute significance of at least four, each model fits its own amplitude of the **full** template. This adds one parameter. The same test runs on training observations alone for each prediction split and inner-orbit jackknife. The jackknife conditions on the fitted outer orbit. The prediction splits search again for both periods.

With `all_folds=True`, eligible fits with positive BIC gain and lower χ² than one orbit get five prediction splits. Each withholds every fifth group of visits, starting from a different group. Gaps longer than half a day separate groups. Training includes the same search for alternative two-orbit solutions as the full fit. The original single split remains the default when no new options are used.

```python
for fold in result.get("folds", []):
    if "reason" in fold:
        print(fold["reason"])
        continue
    print(fold["fold"], fold["training_periods"], fold["prediction_delta_chi2"])
```

Positive prediction Δχ² favors the selected extended model over the simpler training winner. A missing value means at least one prediction was unavailable. The `passed` flag checks model and period agreement only. To assess the calibration itself, compare the same model's `loss` on identical folds with and without the template. A change in the training winner can change the comparison. Keep failed folds visible.

## Sample both periods on a partial arc

Install the optional sampler with `python -m pip install ".[posterior]"`. For a two-orbit fit with or without acceleration, use the same input arrays and template as above. Supply a parallax bias in mas to subtract from the fitted parallax draws. Using a template disables the older conditional outer-mass calculation.

```python
posterior = gm.sample_two_orbits(epoch, result, template=template, parallax_bias=bias_mas)
print(posterior["summary"])
```

Orbit 1 is the inner orbit. Orbit 2 is the outer orbit. The sampler assumes the default search range. It uses ordered log-uniform periods from 1 day, with an inner upper limit of 10,000 days and an outer upper limit of 31,623 days. Phase is uniform over a cycle and eccentricity is uniform from 0 to 0.99. Linear parameters have independent zero-mean Gaussian priors. The default standard deviations are 100 mas for each Thiele–Innes coefficient, 100,000 mas for position, 100,000 mas/yr for proper motion, 1,000 mas for parallax, 100 mas/yr² for acceleration and 20 for the dimensionless template amplitude. The sampler integrates over these parameters and draws their conditional values to propagate uncertainty.

Two local ensembles of 24 walkers start near the same fitted solution. The default is 3,200 steps with 400 discarded. The returned samples retain every tenth step. Review chains shorter than 20 estimated autocorrelation times, ensemble median shifts larger than 0.3 times the 16th–84th percentile half-width, or an outer photocenter amplitude below three such half-widths. The summary flags these as `short_chains`, `ensemble_disagreement` and `weak_outer_axis`.

The fraction of draws above 10,000 days is `joint_outside`. For short arcs it can depend strongly on the priors. Vary `outer_max` and `axis_scale` and check alternative periods and polynomial trends. Local sampling can miss other solutions. No dynamical stability, mass or luminosity constraint is imposed.

## Follow up competing periods

[Refit period alternatives and compare withheld visits](companion_diagnostics.md) before interpreting a companion mass.
