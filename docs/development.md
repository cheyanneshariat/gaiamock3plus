# Installing and testing gaiamock3+

For the notebooks, follow the [installation instructions](../README.md#install). For scripts only, run `python -m pip install .` from the repository root after installing GSL. Import the package with `import gaiamock3plus as gm`.

## Run the tests

From the repository root in a fresh environment, run

```sh
python -m pip install ".[test]"
python src/gaiamock3plus/build_native.py
python -m pytest -q -rs tests
```

The second command builds the solver beside the source for the tests. The notebooks use the installed copy. Reinstall after changing the source.

Some tests need the full scan archive, the official prerelease XML or scanlib. The longer window tests use `GAIAMOCK_SLOW_TESTS=1`. The external v2 epoch error grid is separate.

The native search includes changes to [GaiaMock revision 0cbccb8](https://github.com/NatsukoYamaguchi/gaiamock_dr4/commit/0cbccb8f5a6b9886d276422cbafe3f921aa6e645) to fit a neighbor template during the period search.

Install the [optional DR4 calibration](resolved.md#search-standard-dr4-transits) to run `tests/test_dr4_field.py`. It checks the fit against gaiamock and tests orbit recovery with both a neighbor and a telescope offset.
