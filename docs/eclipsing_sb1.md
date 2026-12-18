# An eclipsing binary with a third star

Use `gm.fit_eclipsing_sb1` when the velocities trace **one star in the eclipsing pair**.
Orbit 1 produces the large, rapid velocity changes. Orbit 2 displaces the
photocenter, delays the eclipses and changes the velocity of the pair's center
of mass. The outer RV is the time derivative of the light delay times the speed
of light. The fitter also corrects the inner RV phase for that delay.

For velocities of the **center of mass** use `gm.fit_orbits` with
`eclipse_times`. For **two measured lines** see the
[spectroscopic triple notebook](../spectroscopic_triple.ipynb).

## Inputs

Use one barycentric time scale and one reference epoch throughout. In this
example all times are TCB relative to J2017.5. Convert other scales first.

- `al` is an [ALData](../examples/README.md) object with calibrated errors
  and the same `time_reference` as the eclipse times.
- `t_mid` contains measured eclipse times in days from the reference epoch.
  `cycles` counts inner orbits from the fiducial eclipse at `T0`.
  Supply uncertainties in seconds. For separate primary and secondary times,
  use half-integer secondary cycles and pass the labels via `kind=`.
- `rv` follows the [single-component velocity convention](../src/gaiamock3plus/sample_fit/joint_rv.py).
  Supply `t_day`, `rv_kms`, `sigma_kms`, `instrument`, the clock fields and
  the component, source, frame and calibration declarations. Check component
  identity, blending and wavelength registration before declaring velocities
  clean. Each instrument gets its own offset.

```python
import gaiamock3plus as gm
from gaiamock3plus.gaiamock_etv import EclipseTimes

clock = dict(time_scale="TCB", reference_epoch_jd=2457936.875)
times = EclipseTimes(t_mid, cycles, sigma_s, P1, T0, time_reference=clock)

for drift in (False, True):
    result = gm.fit_eclipsing_sb1(
        al, times, rv, period_bounds=(210, 15000), quadratic_ephemeris=drift
    )
    fit = result["best"]
    print(fit["inner"].period_days, fit["outer"].period_days, fit["inner_K_kms"])
    print(fit["chi2"], fit["degrees_of_freedom"], fit["bic"], fit["boundary"])
    print(result["astrometry_timing"]["modes"])
```

The search bounds apply to orbit 2. The initial astrometry and timing
search supplies the outer solution. The joint refinement tries four inner
phases around that solution. It uses the measured eclipse clock and allows
a free inner RV phase and eccentricity. The quadratic option fits a constant
change in the eclipse period to first order. The reported inner period
refers to cycle zero. See the [recovery test](../tests/test_eclipsing_sb1.py)
for a complete simulated input.

## Checks

Compare both ephemerides on identical observations. Inspect `chi2_al`,
`chi2_etv`, `chi2_rv` and the residuals in each survey. The three prediction
arrays `predicted_al_mas`, `predicted_oc_s` and `predicted_rv_kms` follow
the input row order. The RV prediction includes both orbits and the offsets.
The fitted parallax is uncorrected. Apply the relevant bias once before
inferring a physical size.

This experimental fit assumes negligible inner photocenter motion, constant
photocenter scaling and a stable velocity tracer. The eclipse timings constrain
the period but do not impose a conjunction geometry. Apsidal motion, eclipse
distortions, blended lines and dynamical timing variations can bias the result.
The output is a local solution. A boundary fit, a competing period or a partial
outer arc warrants a wider search and prediction tests on withheld visits.
