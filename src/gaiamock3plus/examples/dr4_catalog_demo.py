"""Write native-shaped catalog fixtures and a separate blind-injection truth table."""

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path

from astropy import units as u
from astropy.table import Table, vstack
import numpy as np

from gaiamock3plus.dr4_epoch_image import TIME_MODE
from gaiamock3plus.gaiamock_catalog_inputs import json_safe
from gaiamock3plus.orbit_examples import bound_sb2_example, compact_example, eclipsing_example, window_example
from gaiamock3plus.sample_fit.native_example import to_native_al, to_native_mock


FIRST_ID = 6000000000000000000
AL_FILE = "simulated_al.fits"


def target(offset, cohort, **data):
    return dict(source_id=str(FIRST_ID + offset), cohort=cohort, evidence="simulation", **data)


def write_json_lines(path, rows):
    with path.open("x") as stream:
        for row in rows:
            stream.write(json.dumps(json_safe(row), allow_nan=False) + "\n")


def add_ccd_case(directory, target_row):
    sid = target_row["source_id"]
    samples, _, imaging, truth = window_example()
    native = to_native_mock(samples, sid)
    image = native["image_rows"]
    geometry = native["astrometry_rows"]
    geometry["scan_pos_angle"] = image["scan_pos_angle"]
    geometry["parallax_factor_al"] = image["parallax_factor_al"]
    geometry["centroid_pos_al"] = np.full((len(geometry), 10), np.nan) * u.mas
    geometry["centroid_pos_error_al"] = np.full((len(geometry), 10), np.nan) * u.mas
    geometry["used_by_agis_al"] = np.zeros((len(geometry), 10), dtype=bool)
    geometry.write(directory / "image_geometry.ecsv")
    image.write(directory / "image_samples.ecsv")
    transit = np.repeat(np.asarray(image["transit_id"], np.int64), 8)
    variances = [native["variance_provider"](dict(source_id=int(sid), transit_id=int(tid), ccd_index=int(ccd)))
                 for tid, ccd in zip(transit, np.tile(np.arange(2, 10), len(image)))]
    Table(dict(source_id=np.full(len(transit), int(sid), dtype=np.int64), transit_id=transit,
               ccd_index=np.tile(np.arange(2, 10), len(image)),
               variance_e2=np.array(variances) * u.electron**2)).write(directory / "image_variance.ecsv")
    proposal = {key: imaging[key] for key in ("label", "source_ids", "nu", "mean")}
    external = dict(mean=imaging["mean"], covariance=imaging["covariance"],
                    measurement_id="separate simulated positions", relationship="independent",
                    independence_statement="Independent simulated position noise")
    response = dict(samples["lsf_model"], calibration_id="digitized_edr3_lsf_fixture",
                    calibration_provenance=dict(kind="simulation", origin="bundled EDR3 profile"))
    target_row.update(epoch_astrometry="image_geometry.ecsv", epoch_image="image_samples.ecsv",
                      image_options=dict(time_mode=TIME_MODE, exposure_s=native["exposure_s"],
                                         variance_file="image_variance.ecsv", colours=native["colours"],
                                         window_class=native["window_class"]),
                      window_options=dict(lsf_model=response, scene_proposals=[proposal],
                                          independent_measurements={proposal["label"]: external},
                                          search_options=dict(fixed_orbit=(475.2, .41*2*np.pi, .27)),
                                          simulation_provenance=dict(kind="synthetic", generator="window_example",
                                              independent_ccd_noise=True, shared_transit_offsets=False)))
    return dict(source_id=sid, expected_ccd_host=truth["host"], externally_supplied_ccd_period=truth["period_days"])


def demo(directory, prerelease=None):
    sources = []
    rows = []
    truth = []
    for i, (periods, amplitudes, ecc, cohort) in enumerate((
        ((), (), (), "single"), ((173.,), (1.7,), (.23,), "binary"),
        ((83., 1040.), (.8, 4.9), (.29, .23), "two_periods"),
    )):
        data, _, _ = compact_example(periods, amplitudes, ecc)
        row = target(i+1, cohort, epoch_astrometry=AL_FILE)
        rows.append(row)
        sources.append(to_native_al(data, row["source_id"]))
        truth.append(dict(source_id=row["source_id"], injected_periods_days=periods))
    data, timing, _ = eclipsing_example(cancel=True, outer=True)
    row = target(4, "known_inner", epoch_astrometry=AL_FILE, priority=True,
                 inner_orbit=dict(asdict(timing), kind="eclipse"), fit_options=dict(period_bounds=(150., 1800.)))
    rows.append(row)
    sources.append(to_native_al(data, row["source_id"]))
    truth.append(dict(source_id=row["source_id"], injected_periods_days=(920.,)))
    row = target(5, "paired_rv_only", method="rv", fit_options=dict(period_bounds=(180., 1600.)))
    _, pairs, known = bound_sb2_example(seed=1817, n_samples=12)
    row["paired_rv"] = dict(pairs, source_id=row["source_id"], covariance_provenance="generating covariance",
                           epoch_components=np.tile(pairs["components"], (len(pairs["t_day"]), 1)))
    rows.append(row)
    truth.append(dict(source_id=row["source_id"], expected_rv_period=known["outer_period_days"]))
    ccd = target(6, "ccd_fixed_clock", scene_id="simulated pair", blend_suspected=True)
    truth.append(add_ccd_case(directory, ccd))
    rows.append(ccd)
    rows.append(target(7, "linked_neighbor", scene_id=ccd["scene_id"], representative_id=ccd["source_id"]))
    rows.append(target(8, "blend_without_image", blend_suspected=True, epoch_astrometry=AL_FILE))
    sources.append(to_native_al(compact_example((173.,), (1.7,), (.23,))[0], rows[-1]["source_id"]))
    rows.append(target(9, "missing"))
    if prerelease is not None:
        rows.extend(dict(source_id=sid, evidence="prerelease", cohort=cohort, epoch_astrometry=str(prerelease.resolve()),
                         max_orbits=1, fit_options=dict(period_bounds=(50., 2100.)))
                    for sid, cohort in (("1457486023639239296", "Gaia-4"), ("2237987199365376", "quasar")))
    return rows, sources, truth


def blind_grid(repeats):
    sources = []
    rows = []
    truth = []
    rng = np.random.default_rng(624104)
    cohorts = ("single", "binary", "two_periods", "weak_inner", "scan_blend", "annual_degeneracy", "outer_arc")
    for i, cohort in enumerate(cohorts):
        for trial in range(repeats):
            pin = rng.uniform(33, 195)
            pout = rng.uniform(540, 1340)
            periods = {"binary": (pin,), "two_periods": (pin, pout),
                       "weak_inner": (pin, pout), "outer_arc": (pin, 6800.)}.get(cohort, ())
            amplitudes = {"binary": (1.5,), "two_periods": (1.2, 4.7),
                          "weak_inner": (.035, 3.7), "outer_arc": (1.4, 15.)}.get(cohort, ())
            data, _, _ = compact_example(periods, amplitudes, rng.uniform(.05, .63, len(periods)),
                g=rng.uniform(10.5, 15.2), seed=8100+100*i+trial,
                schedule=("north", "sparse", "south")[trial % 3])
            if cohort == "scan_blend":
                data = replace(data, ast_obs=data.ast_obs+0.65*np.sin(3*data.psi)-.37*np.cos(5*data.psi))
            if cohort == "annual_degeneracy":
                data = replace(data, ast_obs=data.ast_obs+1.3*data.plx_factor)
            row = target(100+i*repeats+trial, cohort, epoch_astrometry=AL_FILE)
            rows.append(row)
            sources.append(to_native_al(data, row["source_id"]))
            truth.append(dict(source_id=row["source_id"], injected_periods_days=periods, cohort=cohort))
    return rows, sources, truth


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--prerelease", type=Path, help="add the cached measured ESA positions to the demo")
    parser.add_argument("--grid-repeats", type=int, default=0, help="use the blind simulation grid instead")
    args = parser.parse_args()
    if args.grid_repeats < 0 or args.grid_repeats and args.prerelease is not None:
        parser.error("choose a nonnegative grid size or a demo with optional prerelease positions")
    if args.prerelease is not None and not args.prerelease.is_file():
        parser.error("prerelease must point to the cached ESA file")
    args.output.mkdir()
    rows, sources, truth = blind_grid(args.grid_repeats) if args.grid_repeats else demo(args.output, args.prerelease)
    vstack(sources).write(args.output / AL_FILE)
    write_json_lines(args.output / "targets.jsonl", rows)
    write_json_lines(args.output / "truth.jsonl", truth)


if __name__ == "__main__":
    main()
