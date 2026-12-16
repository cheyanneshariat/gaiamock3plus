# gaiamock3+

gaiamock3+ extends gaiamock to fit Gaia epoch astrometry of triples and higher-order multiples.

**This is a very early beta.** Expect bugs and frequent updates. If you find a bug, please [open an issue](https://github.com/cheyanneshariat/gaiamock3plus/issues). We welcome contributions via [pull requests](https://github.com/cheyanneshariat/gaiamock3plus/pulls).

If you’re using a coding agent, [point it here](AGENTS.md).

## Start with a notebook

Click either plot to read the notebook on GitHub. Both examples include the Gaia DR4 observations, code and fitted orbits. To run them locally, [install gaiamock3+](#install).

| [resolved module](resolved.ipynb) | [unresolved module](unresolved.ipynb) |
|:---:|:---:|
| Fit an orbit in the presence of a nearby star | Test whether one Keplerian orbit explains the motion |
| [![Centroid shifts from a neighbor](docs/pull.png)](resolved.ipynb) | [![Two astrometric orbits](docs/orbits.png)](unresolved.ipynb) |
| Gaia DR4 5022377255197594752 | Gaia DR4 510247135595076224 |
| Including the neighbor changes the period from 23 to 226 days. Spectroscopy gives 224 days. | The inner and outer periods are 45.58 and 635.45 days. |
| Reduced χ² falls from 7.01 to 0.91. | Reduced χ² falls from 129.03 to 1.16. |

## Install

Use Python 3.12 and a C compiler. Install GSL with `brew install gsl` on macOS or `sudo apt install libgsl-dev` on Ubuntu.

```sh
git clone https://github.com/cheyanneshariat/gaiamock3plus.git
cd gaiamock3plus
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install ".[tutorial]"
python -m jupyter lab
```

Get started with the jupyter notebooks `resolved.ipynb` or `unresolved.ipynb`. 

For a catalog search or a partially covered outer orbit, see [checking a second astrometric orbit](docs/unresolved.md).

[Compare competing periods](docs/companion_diagnostics.md) with acceleration, jerk or a measured neighbor. Check predictions on withheld visits and estimate component masses from joint RV fits.

## Fit your own star

Copy the notebook and change the path in `Table.read`. Check the [input columns and error corrections](examples/README.md) before running the fit.

For standard single-peak Gaia DR4 transits, [fit the orbit, neighbor and telescope offset together](docs/resolved.md#search-standard-dr4-transits). This experimental fit uses the DR4 calibration from gaiamock.

[More examples and validation](docs/README.md)

## License

gaiamock3+ is distributed under the [GNU GPL v3 or later](LICENSE). See the [original gaiamock MIT license](LICENSE.gaiamock-MIT) and [third-party notices](THIRD_PARTY_NOTICES).

## Citation

If you use gaiamock3+, please cite **Shariat et al. (in prep.)** and [El-Badry et al. (2024)](https://arxiv.org/abs/2411.00088) for [gaiamock](https://github.com/kareemelbadry/gaiamock).
