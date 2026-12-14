# Search for a 1–100 day orbit

A neighbor can shift the apparent position in a way that repeats with scan angle. Subtracting that shift before searching can also remove part of the orbit. Here the solver can fit the shift and orbit together at every trial period.

## Fit one star

Supply a GaiaMock `ALData` object with a time reference and final uncertainties in mas. Use one row per transit. Keep exact integer IDs or decimal strings. This screen requires at least 20 transits in 12 visibility periods separated by gaps longer than four days.

```python
from gaiamock3plus import ResolvedComponent, resolved_pull, fit_short_period

pull = resolved_pull(data, transit_ids, dra_mas=east, ddec_mas=north,
                     dpmra=mu_east, dpmdec=mu_north, g_mag=g,
                     neighbor_g_mag=g_neighbor, delta_parallax_mas=delta_plx)
star = ResolvedComponent(source_id, transit_ids, data, pull)
result = fit_short_period(star, parallax_bias_mas=bias)
print(result["candidate"], result["selected"])
```

Use neighbor minus target for offsets in mas, proper motions in mas/yr and parallax in mas. Include cos δ in the east coordinate. The template assumes a single peak. Differential parallax affects only the along-scan projection. The catalog geometry can itself be biased.

Apply the epoch uncertainty correction once before fitting. The fit reports the uncorrected parallax. Supply the signed catalog bias to compute `f_phot_msun` from the corrected parallax. Without a bias the mass function stays unset. The mass function describes the center of light.

## Read the result

The search spans 1–10,000 days to allow longer periods to compete. A passing ordinary fit takes precedence even outside 100 days. If it fails and a template is available, the joint fit allows one free scale. Only a passing fit in the short band sets `candidate`.

- `P` and `alt` give the preferred and competing periods in days. `a` and `plx` are in mas. `amp` scales the predicted shift.
- `chi` uses retained visits and subtracts 12 parameters for an ordinary fit or 13 with an independent template. `raw` evaluates the same model on all input visits. Check `removed_indices` against the original rows. Use `clip=False` to repeat the fit with every visit.
- The screen requires five-parameter reduced χ² above 1.3 and orbital reduced χ² below 1.5. The semimajor axis and fitted parallax must each exceed five formal standard errors. The screen checks the search boundaries, competing periods and odd scan harmonics. Formal errors use the local curvature and omit template uncertainty.

## How often did it help?

We added two signals to each of 300 real stars in separate trials. Each star had G < 17, at least 30 visits and a fainter neighbor within 1.5″ with ΔG < 5. We chose difficult stars without an accepted ordinary orbit. Each signal had an amplitude of 3, 6 or 12 times the median calibrated uncertainty. Periods were uniform in log within each decade. The two trials shared orientation, phase, eccentricity and amplitude.

A recovery passed the cuts and landed within 5% of the injected period.

| Method | 1–10 days (300) | 10–100 days (300) |
|---|---:|---:|
| Ordinary fit alone | 33 | 27 |
| Ordinary fit followed by a correction before the search | 66 | 59 |
| Ordinary fit followed by a simultaneous fit | 73 | 63 |

The simultaneous approach gained 16 recoveries and lost five compared with the earlier correction. The earlier method counted either of two corrections as a success. Of 252 trials that found the period but failed a cut, 189 had reduced χ² ≥ 1.5.

The screen also accepted 1 of 900 Gaussian noise trials and 2 of 900 trials with residual signs randomized by visibility period. Each star contributed three trials per noise model. We chose the search order after inspecting controls. These development tests cannot establish catalog purity or completeness. They add signals to measured positions and leave image formation unchanged.

Run `python3 -m pytest -q tests/test_short.py` to check the implementation on synthetic orbits. Repeating the population comparison requires the original epoch sample.
