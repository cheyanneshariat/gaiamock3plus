# Validation of companion-aware orbits next to a resolved neighbor (Gaia DR4)

This report tests `gaiamock3plus.gaiamock_companion.fit_companion_aware` on Gaia DR4 epoch astrometry of stars with a neighbor 0.1–1.5″ away.
For an example with a catalog neighbor, see the [blend notebook](../resolved.ipynb). It uses a free shift amplitude. This report evaluates a separate model.
All numbers come from runs on 11–12 December 2026.

Three kinds of evidence are kept apart:

- **SIM**: simulated epochs (gaiamock scanning law, semi-empirical neighbor pull).
- **INJ**: orbits, and in one test neighbor light, injected into **real** DR4 epochs.
- **REAL**: real stars, with real Gaia SB1 orbits as the reference.

Every fit uses Kareem El-Badry's v2 epochs with `ast_err` multiplied by his k(G, BP−RP).
Distance-dependent numbers use ϖ − `tentative_parallax_bias` (Lindegren et al. 2026).
A **secure** orbit has significance ≥ 5, no scanning-law period and no harmonic disagreement.
An orbit is **recovered** when it is secure and its period is within 5 % of the true one.
The expected S/N of an orbit is a0/σ × √(N/2), with σ the robust scatter of the host's epochs about a five-parameter fit.

## 1. Result

The fit passes at 1.0–1.5″ for G < 17, and at 0.6–1.0″ for G < 15.
It fails at 0.3–0.6″ and at 0.6–1.0″ for G 15–17.
It is withheld at 0.1–0.3″.
Bound and unrelated neighbors both pass when the fit uses the neighbor's own motion (section 6).

| Neighbor separation | G < 13 | G 13–15 | G 15–17 |
|---|---|---|---|
| 1.0–1.5″ | **pass** | **pass** | **pass** |
| 0.6–1.0″ | **pass** | **pass** | fail (A2: completeness) |
| 0.3–0.6″ | fail (A4: real orbit sizes) | fail | fail |
| 0.1–0.3″ | withheld | withheld | withheld |

## 2. Acceptance criteria

The criteria were written before any injection or holdout result was read.
Two dated changes were added before the relevant results came in.
The first splits the volume test by brightness.
The second pools the purity count with a larger null sample, because 59 hosts are needed for a 5 % upper limit.
It changed no verdict.

- **A1 purity.** Stars without an orbit give a secure orbit in ≤ 2 % of cases, with a 95 % upper limit ≤ 5 %.
- **A2 completeness.** Injected orbits with expected S/N ≥ 20 are recovered within 15 points of isolated stars at the same S/N.
- **A3 calibration.** Median a0 ratio 0.95–1.05. Widths of the error-normalized a0 and P residuals ≤ 1.5. Median parallax shift within ±0.5σ.
- **A4 real orbits.** On the half of the Gaia SB1 hosts not used to set the noise model, recovery matches the default fit, and the orbit size a0 sin i agrees with the spectroscopic a1 sin i.

A regime-by-brightness cell passes only if its separation regime passed.
It is withheld with fewer than 20 null hosts or fewer than 40 recovered injections.

## 3. Why the fits failed before

For 749 s1 SB1 stars with ≥ 25 v2 transits, a blind period search was compared with a fit at the known SB1 period, eccentricity and periastron time (REAL).

| Separation | Stars | Recovered | Too little signal | Deeper wrong period | Right period, not secure | Search missed |
|---|---|---|---|---|---|---|
| isolated | 514 | 75 % | 2 % | 19 % | 3 % | 0 % |
| 0.3–0.6″ | 64 | 27 % | 33 % | 27 % | 12 % | 2 % |
| 0.6–1.0″ | 100 | 54 % | 11 % | 23 % | 12 % | 0 % |
| 1.0–1.5″ | 68 | 76 % | 1 % | 19 % | 3 % | 0 % |

- The optimizer missed a deeper minimum in 2 of 749 stars.
- Below 0.6″ the main loss is information. The v2 epochs drop transits with two peaks in the window. With all transits kept, recovery at 0.3–0.6″ rises from 27 % to 44 %.
- The extra scatter near a neighbor has heavy tails (Student-t, ν ≈ 3). At 0.3–0.6″, 47–60 % of the misses have e > 0.9, against 4 % for isolated stars.

![Failure map](companion_aware_fig1_failure_map.png)

## 4. Bright SB1 hosts (s1; INJ and REAL)

| Separation | Hosts | False orbits (A1) | Recovered at S/N ≥ 20 vs isolated (A2) | a0 ratio | a0 error width | P error width | ϖ shift | a0 sin i / a1 sin i (half B) | Verdict |
|---|---|---|---|---|---|---|---|---|---|
| 0.1–0.3″ | 3 | 0/3 | – | – | – | – | – | – | withheld |
| 0.3–0.6″ | 64 | 1/64 | 0.59 vs 0.67 | 1.00 | 1.14 | 1.08 | +0.03σ | 0.69 (4 orbits) | fail |
| 0.6–1.0″ | 100 | 1/100 | 0.71 vs 0.70 | 1.01 | 1.00 | 1.01 | −0.13σ | 0.98 | pass |
| 1.0–1.5″ | 68 | 0/68 | 0.73 vs 0.75 | 1.00 | 0.92 | 0.93 | +0.01σ | 0.91 | pass |

Frozen holdout (REAL, 1,108 stars, P_SB1 ≤ 1,000 d, judged once):

| Separation | n | Default fit | Companion-aware | Orbits > 1.2 × spectroscopic size (default / aware) |
|---|---|---|---|---|
| isolated | 478 | 86 % | 87 % | 3.2 % / 3.4 % |
| 0.3–0.6″ | 50 | 26 % | 24 % | 38 % / 33 % |
| 0.6–1.0″ | 92 | 59 % | 61 % | 17 % / 11 % |
| 1.0–1.5″ | 70 | 81 % | 80 % | 5.3 % / 3.6 % |

## 5. Volume hosts by brightness (INJ)

Null sample: 3,854 hosts within 200 pc with χ²ν ≤ 1.3 and a resolved neighbor within 1.5″. The companion-aware fit gave no secure orbit in any of them.

| Separation | G | Null hosts | Recovered vs bright isolated (S/N ≥ 20) | a0 error width (aware / plain) | Verdict |
|---|---|---|---|---|---|
| 0.6–1.0″ | < 13 | 148 | 0.69 vs 0.76 | 0.88 / 1.35 | pass |
| 0.6–1.0″ | 13–15 | 141 | 0.61 vs 0.76 | 0.96 / 1.43 | pass |
| 0.6–1.0″ | 15–17 | 814 | 0.53 vs 0.72 | 0.84 / 1.14 | fail (A2) |
| 1.0–1.5″ | < 13 | 1,106 | 0.74 vs 0.77 | 0.80 / 1.00 | pass |
| 1.0–1.5″ | 13–15 | 347 | 0.68 vs 0.76 | 0.90 / 1.19 | pass |
| 1.0–1.5″ | 15–17 | 822 | 0.63 vs 0.72 | 0.85 / 0.97 | pass |

**Faint isolated controls.** Orbits injected into 747 isolated hosts (no DR4 resolved pair, 200 pc, χ²ν ≤ 1.3) separate faintness from the neighbor:

| Hosts at G 15–17 | S/N 20–40 | S/N 40–80 | S/N > 80 |
|---|---|---|---|
| isolated | 0.53 | 0.70 | 0.82 |
| neighbor at 1.0–1.5″ | 0.44 | 0.63 | 0.79 |
| neighbor at 0.6–1.0″ | 0.33 | 0.56 | 0.70 |

Faintness alone costs about 5 points. The neighbor at 0.6–1.0″ costs another 12–20 points. No isolated host gave a secure orbit without an injection (0 of 747).

**Errors on the volume hosts themselves (post-hoc check).** The A3 widths above pool the quiet null hosts with the volume hosts. The volume hosts alone have χ²ν > 1.3. Injections into them (two seeds, hosts whose own data show no orbit) give wider error-normalized residuals:

| Separation | G | a0 error width | P error width |
|---|---|---|---|
| 0.6–1.0″ | < 13 | 1.46 | 1.36 |
| 0.6–1.0″ | 13–15 | 1.18 | 1.41 |
| 1.0–1.5″ | < 13 | 1.11 | 1.27 |
| 1.0–1.5″ | 13–15 | 0.99 | 1.06 |
| 1.0–1.5″ | 15–17 | 1.03 | 1.38 |

These stay within the 1.5 limit, but formal errors on high-χ² hosts are 1.1–1.5 times too small.

![Injections](companion_aware_fig2_injections.png)

## 6. Bound and unrelated neighbors

**Test.** I added a synthetic neighbor to the real v2 epochs of 747 isolated hosts within 200 pc (G 13–17). The neighbor light follows the calibrated pull model, with the measured scatter in its amplitude, plus Student-t excess noise. The host epochs and their noise are real.
- Bound neighbor: same parallax as the host, relative orbital motion of a few mas/yr.
- Unrelated neighbor: a field star with parallax 0.05–1 mas and its own proper motion. Against a host at 5–20 mas, it moves by 100–700 mas over 5.5 yr.
- Per host and kind: one data set without an orbit, and three with an injected orbit. Separations 0.15–1.5″, ΔG −1.5 to 6.
- Two-peak transits are kept here. Real v2 drops them, so recovery below 0.6″ is optimistic.

Recovered at S/N ≥ 20, by neighbor motion and how the fit treats it. For comparison, the same hosts without a neighbor recover 0.53 at S/N 20–40, 0.70 at S/N 40–80 and 0.82 above 80.

| Neighbor | Fit uses | 0.15–0.3″ | 0.3–0.6″ | 0.6–1.0″ | 1.0–1.5″ | False orbits (no-orbit sets) |
|---|---|---|---|---|---|---|
| bound | its own motion | 0.26 | 0.40 | 0.63 | 0.70 | 0 / 747 |
| bound | motion chosen by the fit | 0.22 | 0.39 | 0.59 | 0.70 | 2 / 747 |
| bound | neighbor ignored | 0.13 | 0.23 | 0.39 | 0.58 | 9 / 747 |
| unrelated | its own motion | 0.30 | 0.49 | 0.61 | 0.70 | 2 / 747 |
| unrelated | parallax difference ignored | 0.27 | 0.47 | 0.61 | 0.68 | 2 / 747 |
| unrelated | motion chosen by the fit | 0.26 | 0.48 | 0.60 | 0.69 | 4 / 747 |
| unrelated | common motion assumed | 0.14 | 0.27 | 0.50 | 0.65 | 15 / 747 |
| unrelated | neighbor ignored | 0.14 | 0.20 | 0.35 | 0.52 | 37 / 747 |

- With the neighbor's own motion, the errors are honest for both kinds. The a0 error widths are 0.96–1.16. The P widths are 0.87–1.26. The median parallax shift is below 0.07σ.
- A field star treated as bound loses 5–22 points. It gives false orbits in 11 of 162 no-orbit sets at 0.15–0.3″ (7 %). Its a0 errors are 1.5 times too small at 0.3–0.6″.
- Ignoring only the parallax difference costs ≤ 3 points. It shifts the parallax by +0.20σ at 0.15–0.3″ and +0.15σ at 0.3–0.6″.
- The fit picks the right motion for 94 % (bound) and 89 % (unrelated) of neighbors at 0.15–0.3″. At 1.0–1.5″ it is 68 % and 73 %. The wrong picks there cost little, because the pull is weak.
- A fit that ignores the neighbor gives a0 errors 1.5–7.5 times too small, and false orbits in up to 10 % of no-orbit sets.

**Real field-star neighbors (REAL, no truth).** I fitted 100 pc hosts with a gaia_source neighbor at 0.1–1.5″ whose own parallax differs from the host's by > 5σ and > 30 %. 434 such hosts have ≥ 25 v2 transits (median G 14.7, median ϖ 12.9 mas).
- With the field star's own motion, 22 hosts get a secure orbit. Assuming common motion gives 25. Ignoring the neighbor gives 30.
- 6 hosts are secure only when the field star's motion is ignored. 3 are secure only with it. All 19 secure in both fits agree in period.
- The orbit parallax changes by a median 0.34σ at 0.6–1.5″ and 1.8σ at 0.3–0.6″ (38 hosts) between the two motions.
- 76 more hosts have only two-parameter neighbors. The fit chose a bound motion for 47 neighbors and a field-star motion for 34.

The volume run used DR4 resolved pairs. Their solutions assume a common parallax. 95 % of those neighbors enter with the relative proper motion measured by the pair solution. The other 5 % have a fixed-position solution and enter with the host's motion.

**The motion test on noisier hosts (REAL).** I reran the 87 volume quality orbits whose neighbor has a fixed-position solution with the motion test. 86 keep a secure orbit at the same period, with a median a0 ratio of 1.000. The test preferred a field star for 54 of the 87 hosts and for 282 of 819 other accepted hosts. Gaia's pair solution found no relative motion for these neighbors, while a field star would move by a median 235 mas over 5.5 yr. On hosts with χ²ν > 1.3, a time-varying field-star pull can absorb part of the extra signal. **Use the motion test only for neighbors without any measured relative motion, and only as validated here on quiet hosts.**

![Bound and unrelated neighbors](companion_aware_fig4_motion.png)

## 7. Error regimes

**Contrast.** On real neighbors (INJ into real v2 epochs of 200 pc hosts), recovery at S/N ≥ 20 falls as the neighbor gets brighter:

| Separation | ΔG < 0 (neighbor brighter) | ΔG 0–1 | ΔG 1–2 | ΔG 2–4 | ΔG > 4 |
|---|---|---|---|---|---|
| 0.6–1.0″ | 0.40 | 0.53 | 0.58 | 0.66 | 0.77 |
| 1.0–1.5″ | 0.52 | 0.64 | 0.67 | 0.73 | 0.78 |

The errors stay honest for brighter neighbors (a0 width 0.92–0.95). With synthetic neighbors that follow the pull model exactly, a brighter neighbor at ≥ 0.6″ recovers 0.57–0.73. Fainter synthetic neighbors give 0.56–0.72. The counting noise is about ±0.06. The loss on real neighbors therefore most likely comes from a pull that the model describes poorly for bright neighbors. It is probably not a loss of information. Within the accepted regimes, completeness for ΔG < 1 is 13–36 points below isolated stars. Purity and errors still pass.

**Number of transits.** On real neighbors at ≥ 0.6″, recovery is 0.41–0.44 with 25–35 transits, 0.60–0.65 with 35–50, and 0.73–0.77 with > 80. The errors stay honest in every bin (a0 width 0.77–1.04).

**Host brightness.** Covered by the regime table. At 0.6–1.0″, G 15–17 fails completeness (A2).

**Scan-angle coverage.** The isolated hosts span coverage 0.50–0.91 (10th–90th percentile). Recovery shows no consistent trend with coverage. The bin-to-bin scatter is about ±0.15 (panel c below).

**The neighbor is the binary.** I put a 0.5–10 mas orbit on the neighbor's light center and no orbit on the host. The companion-aware fit gave the host a secure orbit in 4 of 1,494 cases (0.3 %). None was at the neighbor's period. The fit that ignores the neighbor did so in 14 cases (0.9 %).

**No orbit at all.** Real low-χ² hosts with real neighbors: 0 of 3,854 secure. Faint isolated hosts: 0 of 747. Synthetic neighbors with the true motion: 2 of 1,494.

![Error regimes](companion_aware_fig5_regimes.png)

## 8. A neighbor at the wrong position or missing (REAL and SIM)

s1 blended hosts, full-transit epochs, `fit_blended_orbit` (pull model without the s1_v2 noise), holdout closed.
Recovery of the SB1 orbit (P_SB1 ≤ 1,000 d) when the catalog neighbor is given, moved, located from the multipeak flags, or ignored:

| Separation | Hosts | Given | Moved 50 mas | Moved 100 mas | Multipeak-located | Ignored |
|---|---|---|---|---|---|---|
| 0.1–0.3″ | 110 | 0.24 | 0.20 | 0.19 | 0.13 | 0.13 |
| 0.3–0.6″ | 267 | 0.48 | 0.44 | 0.40 | 0.33 | 0.25 |
| 0.6–1.0″ | 111 | 0.73 | 0.72 | 0.69 | 0.67 | 0.54 |
| 1.0–1.5″ | 64 | 0.93 | 0.93 | 0.93 | 0.90 | 0.85 |

- With the neighbor ignored, 30 % (0.3–0.6″) and 19 % (0.6–1.0″) of recovered orbits are > 1.2 times the spectroscopic size. With the catalog neighbor it is 12 % and 2 %.
- Simulated null data sets (360, no orbit): secure false orbits 0/360 with the neighbor given, 6/360 with the multipeak-located neighbor, 8/360 with the neighbor ignored.
- The multipeak flags locate no neighbor below 0.3″ and locate 21 % at 0.3–0.6″. A catalog position is needed.

## 9. Regimes that fail, and why

- **0.1–0.3″, withheld.** v2 keeps ≥ 25 transits for only 3 s1 hosts. With all transits, recovery is 22 % on 110 stars. A fit of the two peaks in the window, or an epoch product that keeps two-peak transits, is needed.
- **0.3–0.6″, fail.** Injections pass A1–A3, but real SB1 orbits come out the wrong size. On the holdout, a third of the recovered orbits are > 1.2 times too large. The size errors appear at the known SB1 period too, so the period search does not cause them. They scatter in both directions and do not depend on the contrast. Two causes remain open: neighbor light in the RVS window, which changes the spectroscopic amplitude, and pull residuals absorbed by the orbit. Independent RVs of a few hosts would separate them.
- **0.6–1.0″ at G 15–17, fail.** Recovery is 19 points below bright isolated stars and 12–20 points below faint isolated stars at the same S/N. The plain fit loses the same orbits. The excess noise near a faint host is large compared with its formal errors.
- **Brighter or near-equal neighbors inside the accepted regimes.** For ΔG < 1, completeness is 13–36 points below isolated stars on real neighbors. Purity and errors pass. The pull model probably needs a recalibration for bright neighbors.

## 10. Repeat the software checks

Run `python3 -m pytest -q tests/test_gaiamock_companion.py` from the source folder. The population results above require separate DR4 epoch data and calibration files.
