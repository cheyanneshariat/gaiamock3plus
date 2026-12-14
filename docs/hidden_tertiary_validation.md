# Hidden-tertiary cascade: validation (v5 run, 11 Dec 2026)

The cascade finds an inner photocenter orbit plus a second signal (an outer orbit, an acceleration or a jerk) in Gaia DR4
epoch astrometry of unresolved stars. It then tests whether the inner orbit is real and limits the outer mass.

**Result.** We call the kept sample "gold". It holds inner periods of 3 d or longer, measured with at least 30 transits.
Gaia epoch velocities support the inner period for 757 of the 884 stars with enough velocity sensitivity (86%).
This fraction applies only to that subset.
No false inner orbit was kept in 2,580 outer-only injections, 1,620 of which carry real DR4 noise.
For strong injected inner orbits (a0 more than 5 times the epoch error), the cascade recovers 89% with at least 60 transits.
It recovers 59% with 45–59 transits and 23% with 30–44.

![Validation](hidden_tertiary_validation.png)

*(a) Gaia-RV confirmed fraction of real inner orbits, among RV-sensitive stars, against inner period (shaded: below 3 d).
(b) Injected inner orbits recovered at the right period, against a0 / epoch error. (c) Against the number of transits:
strong injections recovered and real gold orbits confirmed by RVs (dashed: the 30-transit floor). (d) The
competing-inner-period cut: RV agreement and strong-injection recovery against the cut value.*

## Definitions

- **Sample.** 744,033 stars within 200 pc have DR4 epoch astrometry. Of these, 22,956 passed the two-signal screen in the
  earlier coarse-grid run. Their 5-parameter and one-orbit reduced χ² both exceed 1.3, with epoch errors scaled by
  k(G, BP−RP) from El-Badry et al. (2026, in prep.). This run refits them on the fine period grid, and 21,518 still pass.
- **Two-signal.** An extended model beats the best simpler model by ΔBIC > 10, and the screen passes.
- **Strict.** The inner orbit passes Kareem's basic cuts (a0/σ > 5, ϖ/σ > 5, χ²ν < 3, no period or eccentricity edges).
  It also needs 4 of 5 jackknife folds, no scanning-law or parallax-significance flag, Δχ²_alt ≥ 25 and ΔBIC_scan ≥ 10.
- **Gold.** Strict, with no competing solution that has a different inner period within Δχ²_pair < 25.
  A competing solution that changes only the outer period keeps the orbit. Such a star is flagged "outer period ambiguous".
- **Kept.** Gold with at least 30 transits. An inner period below 3 d also needs an RV, eclipse or ESA period.
- **RV-confirmed.** A blind period search of the clean Gaia epoch RVs (0.5–3,000 d, outer signal removed) puts its highest
  peak within 1/span of the inner frequency, with Δχ² > 25.
  **RV-sensitive** means at least 10 clean RVs, with an expected Δχ² > 100 at sin i = 0.5 for a dark companion.

## Checks

| Check | Data | Sample | Result |
|---|---|---|---|
| Gaia epoch RVs, kept gold (P_in ≥ 3 d, ≥ 30 transits) | REAL | 884 RV-sensitive | **757 confirmed (85.6%)** |
| Gaia epoch RVs, strict | REAL | 994 RV-sensitive | 804 (80.9%) |
| Gaia epoch RVs, no tests | REAL | 7,285 RV-sensitive | 1,029 (14.1%) |
| Gaia epoch RVs, gold, any star with ≥ 10 RVs | REAL | 1,224 | 864 (71%) |
| ESA DR4 two-body orbit, gold | REAL | 1,051 with an ESA orbit | inner period agrees within 2% for 906 (86%); 758 of these are SB or eclipsing solutions (independent data) |
| Gaia's own two-orbit solutions (DR4 multiple-orbit table) | REAL, same astrometry | 508 in the sample | inner period within 10% for 496 (98%); both periods for 410 (81%); 397 of 400 gold agree |
| Kepler triples with eclipse-timing outer orbits (Borkovits et al. 2016) | REAL, independent timing | 61 with DR4 epochs | outer period within 10% for 41 (33 of the 37 that pass Kareem's long-period rule A); **0 inner orbits kept** (see below) |
| Injections, two orbits (real epoch geometry, physical masses, Gaussian noise) | INJECTION | 1,440 | gold recovers 280 (19%); strong orbits 207 of 307 (67%); 1 kept at a wrong inner period |
| Null, outer orbit only, Gaussian noise | INJECTION | 960 | 85 pass the screen, 2 two-signal, **0 kept** |
| Null with real systematics: real residuals of well-fit one-orbit stars plus an outer-only orbit | INJECTION into REAL noise | 1,620 (+ 540 residual-only) | 420 pass the screen, 11 two-signal, **0 false inner orbits kept** (see below) |
| Committed module against the production run | REAL | 60 stars | same model, ΔBIC, inner period and tier for all 60; outer-mass limits within 10% for 41 of 43 stars with M3 < 1.5 M☉ (see below) |

**Null with real systematics.** The geometry stars are 540 stars that the cascade fit well with one orbit
(one-orbit χ²ν < 1.5, no two-signal model ahead by ΔBIC > 10). We refit each star with one orbit. We then subtract only that
orbit, which keeps the star's own parallax, proper motion and every real epoch-level systematic. Each star then received
three dark outer orbits: M3 from 0.1 to 1.5 M☉, P_out from 50 to 10⁴ d, isotropic. A residual-only control was also run.
None of the residual-only controls passes the screen. Three outer-only injections end as kept two-signal fits. In all
three, the "inner" orbit is the injected orbit, and the second signal is a weak acceleration (ΔBIC 12–18) beside a very
strong orbit (a0/σ = 65–220). So the inner orbit is real there, but the claimed third body is spurious.
The real-noise rate of such fits is 3 in 1,620 (0.2%). The Gaussian-noise null gives none.

**Kepler triples.** These 61 Kepler eclipsing binaries have outer orbits measured from eclipse timing
(Borkovits et al. 2016). Their inner periods are 0.26–4.4 d. At these distances the inner photocenter orbit is far below
Gaia's precision, so any kept inner orbit would be false. The cascade keeps none. Fourteen stars end as two-signal fits.
All 14 fail Kareem's basic cuts, and 11 of them put the false inner period at 1.0–1.7 d. This is the look-elsewhere
pile-up of regime 2 below, now seen in real data. The adopted model recovers the timing outer period within 10% for
28 of 31 stars with P2 < 1,000 d, 12 of 23 at 1,000–2,000 d and 1 of 7 above 2,000 d. Gaia's 5.5-yr baseline limits
the long periods.

**Committed module against production.** The repo module was rerun on 60 real stars from the production run, chosen
across all outcomes. It reproduces the selected model, the ΔBIC, the inner period and the keep tier for every star.
The outer-mass limit uses a new sampler. For the 43 stars where production gives a 3σ M3 limit below 1.5 M☉,
the two limits agree within 10% for 41 (ratio 0.73–1.05, median 1.00). The 10 stars with larger limits disagree by
up to a factor of 100. Nine of them have P_in < 2 d, and both samplers give an unphysical outer mass there (regime 6).

## Rules and their evidence

| Rule | Evidence (REAL: RV-sensitive confirmed fraction; INJECTION: strong orbits recovered) |
|---|---|
| Competing solution with a different inner period, Δχ²_pair < 25 → reject | REAL: 35 of 86 (41%) for these stars, against 688 of 809 (85%) for stars without one. A competing solution that changes only the outer period: 81 of 99 (82%), so these stars are kept. INJECTION: the cut costs 16 of 223 strict recoveries. |
| At least 30 transits | REAL gold: 0 of 5 below 30; 14 of 19 (74%) at 30–44; 119 of 160 (74%) at 45–59; 636 of 724 (88%) at ≥ 60. INJECTION: 1 of 20 (5%), 9 of 39 (23%), 47 of 80 (59%), 150 of 168 (89%). |
| P_in < 3 d needs an RV, eclipse or ESA period | REAL gold: 12 of 24 (50%) below 3 d (2 of 12 at 1–1.5 d; 10 of 12 at 1.5–3 d), against 151 of 158 (96%) at 3–10 d. |

## Regimes that still fail

1. **Fewer than about 45 transits.** Several period pairs then fit almost equally well. Strong injected orbits are
   recovered at most 23% of the time, and real kept orbits are 74% RV-confirmed. The data cannot separate the solutions.
2. **Inner periods of 1–3 d.** Two-thirds of the independent trial frequencies lie there, so the look-elsewhere effect is
   largest. Only 2 of 12 gold orbits at 1–1.5 d are RV-confirmed. A finer period grid does not help (held-out pass 4% in the
   11 Dec pilot). These orbits need an independent period.
3. **Inner periods of 100–1,000 d.** The RV-confirmed fraction falls to 77% among RV-sensitive stars. It is 54% among all stars
   with 10 or more RVs. Part of the drop is the RV test itself, whose sensitivity falls as K drops. Part may be inner and
   outer orbits trading places when both are long.
4. **Orbits inside the scanning-law windows** (31.2–31.8, 90.0–92.7, 95.4–96.8, 181.2–184.6 d). These are flagged by
   design, as in Kareem's catalog, so real orbits there are lost. Four of the 19 strongest injections (a0/σ > 30) fail
   only because of this flag. An RV period can rescue them.
5. **Spurious accelerations beside very strong single orbits.** See the real-noise null: 3 in 1,620, at ΔBIC 12–18.
   A two-signal claim made by orbit plus acceleration at ΔBIC < 20, next to an orbit with a0/σ > 50, needs care.
6. **Outer-mass limits for short outer periods beside a 1–2 d inner orbit.** The outer posterior then has several narrow
   period modes. The two samplers disagree there by up to a factor of 100. Both give 3σ M3 limits of 2–500 M☉, which
   means the two-orbit model is wrong for these stars. The limit carries a flag when the effective sample size stays low. Stars flagged "outer period
   ambiguous" have less secure limits.
7. **Luminous tertiaries.** The mass limits assume a dark outer companion. Earlier simulations show the SB2 light test
   fails: it returned ρ = 1.06 where 0.93 was expected. A luminous companion makes M3 larger than the dark-companion value.
8. **Error budget.** Epoch errors use Kareem's k grid only. In the earlier benchmark, adding Gaia's published astrometric
   jitter brought 19 of 24 Gaia two-orbit references to χ²ν < 1.5. So some excess noise is still unmodelled.
9. **Close neighbors (< 0.6″) are outside this module.** The cascade assumes one unresolved photocenter. Blended pairs
   belong to the resolved-regime fitter.
