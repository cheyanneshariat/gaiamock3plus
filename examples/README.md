# Gaia DR4 example data

Use one row per transit. Preserve the column names and the sign of the parallax factor.

| Column | Value | Unit |
|---|---|---|
| `t_ast_yr` | Time from J2017.5 (TCB) | yr |
| `psi` | Scan angle | rad |
| `plx_factor` | Along-scan parallax factor | dimensionless |
| `ast_obs` | Along-scan position | mas |
| `ast_err` | One standard error on that position | mas |
| `transit_id` | Exact integer ID (blend only) | |
| `multipeak` | 1 for multiple peaks, 0 otherwise (blend only) | |

## [resolved module](../resolved.ipynb)

[blend.csv](blend.csv) contains 56 transits of Gaia DR4 5022377255197594752. Its neighbor is Gaia DR4 5022377255197594755. We include their parallax difference in the along-scan separation. Gaia gives no effective wavenumber for the target, so we adopt 1.5 μm⁻¹.

We grouped the Flatiron Bhumi DR4 CCD positions by transit. We required at least three CCDs used for along-scan astrometry and six clean CCDs. We applied a 5σ clip within each transit and kept all 33 visits with multiple peaks. Both fits include the same extra uncertainty from blending. The fit without the centroid shift has 44 degrees of freedom. Fitting the shift leaves 43.

We excluded this star from the noise calibration. We chose it for the tutorial after checking the spectroscopic period and the predictions. For the prediction test, a gap longer than 12 hours starts a new group. We withheld the last fifth of groups from both fits. See [the larger sample](../docs/companion_aware_validation.md) for tests of a related correction.

## [unresolved module](../unresolved.ipynb)

[triple.csv](triple.csv) contains 124 transits of Gaia DR4 510247135595076224 from the El-Badry v2 epoch sample. We already multiplied the uncertainties by 1.06036 to account for magnitude and color. Apply this correction only once.

We selected this system from Gaia’s DR4 multiple-orbit catalog. We searched for both periods without using the catalog values. The fits with one and two orbits have 112 and 105 degrees of freedom, respectively.

## Reading the plots

Gaia measures along the scan. In the sky plots we add each along-scan residual to the fitted position. The perpendicular coordinate comes from the model. The bars show ±1σ along the scan. The semimajor axis describes the center of light.

For the phase plots, we subtract the other orbit and the fitted northward motion. We divide by sin ψ to recover the east offset. We plot only scans with |sin ψ| ≥ 0.3 because small projections amplify the errors. The bars omit uncertainty in the subtracted motion.
