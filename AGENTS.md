# Using gaiamock3+ with a coding agent

**This is a very early beta.** Expect bugs and frequent updates. Check the code and examples in the version you’re using.

Start with the example closest to the science question.

- [Resolved](resolved.ipynb) fits the target with and without light from a catalog neighbor. If both stars have epoch astrometry, see the [pair fit](docs/resolved.md).
- [Unresolved](unresolved.ipynb) compares one orbit, acceleration, scan-angle terms and two orbits. Check which model won. An acceleration can also trigger the second-signal flag.

## Fit a new target

1. Keep the example files intact. Work on a copy of the notebook with a new input path.
2. Check the [input units and error corrections](examples/README.md). Preserve Gaia IDs as integers or decimal strings. Apply each correction once.
3. Fit the same visits with the same uncertainties. Record any excluded visits and why. Keep astrometry-only fits distinct from fits that use velocities or a known period.
4. Report competing periods, reduced χ², ΔBIC and prediction errors on withheld visits when available. State the number of visits and fitted parameters. Explain any change in the preferred period.
5. Record the Gaia release, source ID, code revision and settings. A photocenter orbit alone cannot establish that a companion is dark.

## Report bugs and contribute

For a [bug report](https://github.com/cheyanneshariat/gaiamock3plus-beta/issues), include the code revision, a minimal example, what you expected and what happened. Use public or simulated data.

We welcome [pull requests](https://github.com/cheyanneshariat/gaiamock3plus-beta/pulls). For a bug fix, include a test that reproduces the problem. Get the user’s approval before submitting an issue or pull request.

Follow the [test instructions](docs/development.md). Run both notebooks from a fresh kernel after changing a fit. Check the saved plots, update affected numbers and report skipped tests. Keep private data and credentials out of commits.

For papers, follow the [citation guidance](README.md#citation).
