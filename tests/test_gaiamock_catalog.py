import fcntl
import json
import os
from pathlib import Path
import shutil

from astropy import units as u
from astropy.table import Table, vstack
import numpy as np
import pytest

from gaiamock3plus.examples.dr4_catalog_demo import AL_FILE, demo, target, write_json_lines
from gaiamock3plus.gaiamock_catalog import export_catalog, run_catalog
from gaiamock3plus.gaiamock_catalog_inputs import ChangedInput, ProductFiles
from gaiamock3plus.orbit_examples import compact_example
from gaiamock3plus.sample_fit.native_example import to_native_al


def export(state, path):
    provenance = export_catalog(state, path)
    return [json.loads(line) for line in path.read_text().splitlines()], provenance


def test_catalog_native_products_and_resume(tmp_path, monkeypatch):
    prerelease = os.environ.get("GAIA_DR4_PRERELEASE")
    specs, tables, _ = demo(tmp_path, Path(prerelease) if prerelease else None)
    al_path = tmp_path / AL_FILE
    vstack(tables).write(al_path)
    manifest = tmp_path / "targets.jsonl"
    write_json_lines(manifest, specs)
    state = tmp_path / "state.sqlite"
    settings = dict(period_bounds=(25., 2400.), backend="native", table_cache=4)
    first = run_catalog(manifest, state, limit=1, **settings)
    assert first["counts"] == {"pending": len(specs) - 1, "fitted": 1}
    before, _ = export(state, tmp_path / "partial.jsonl")
    assert len(before) == len(specs)
    assert before[1]["catalog_state"] == "pending"
    calls = []
    original = ProductFiles._read_table

    def counted(path):
        calls.append(path)
        return original(path)

    monkeypatch.setattr(ProductFiles, "_read_table", staticmethod(counted))
    finished = run_catalog(manifest, state, **settings)
    assert finished["processed"] == len(specs) - 1
    assert finished["counts"] == {"fitted": len(specs)-3, "linked_scene": 1, "withheld": 2}
    assert calls.count(al_path) == 1
    assert run_catalog(manifest, state, **settings)["processed"] == 0
    after, provenance = export(state, tmp_path / "final.jsonl")
    assert after[0] == before[0]
    assert [r["source_id"] for r in after] == [r["source_id"] for r in specs]
    rows = {row["cohort"]: row for row in after}
    assert rows["single"]["cascade_stage"] == "single_star"
    assert rows["binary"]["supported_periods_by_observable"]["al"] == pytest.approx([173.], abs=1.)
    assert sorted(rows["two_periods"]["supported_periods_days"]) == pytest.approx([83., 1040.], abs=4.)
    known = rows["known_inner"]
    assert known["inner_timing"]["period_origin"] == "external"
    assert known["supported_periods_days"] == pytest.approx([920.], abs=3.)
    paired = rows["paired_rv_only"]["supported_periods_by_observable"]
    assert paired["al"] == [] and paired["rv"] == pytest.approx([810.], abs=5.)
    ccd = rows["ccd_fixed_clock"]
    assert ccd["used_products"] == ["epoch_image"]
    assert ccd["products"]["epoch_image"]["noise_model"] == "external_variance_provider"
    assert ccd["supported_periods_days"] == []
    assert ccd["ccd_candidate"]["host"] == "star 1"
    assert ccd["ccd_candidate"]["period_origin"] == "fixed_external"
    assert rows["linked_neighbor"]["representative_id"] == ccd["source_id"]
    assert not rows["blend_without_image"]["used_products"]
    assert rows["blend_without_image"]["window_routing_reason"] == "image_product_unavailable"
    assert rows["missing"]["reason"] == "no_usable_products"
    assert all(len(digest) == 64 for digest in provenance["inputs"].values())
    if prerelease:
        assert rows["Gaia-4"]["supported_periods_days"] == pytest.approx([578.55], abs=.15)
        assert rows["quasar"]["cascade_stage"] == "single_star"
    with pytest.raises(FileExistsError):
        export_catalog(state, tmp_path / "final.jsonl")
    with pytest.raises(ValueError, match="settings changed"):
        run_catalog(manifest, state, period_bounds=(25., 2400.))


def test_screen_records_deferral_and_random_full_fit_audit(tmp_path):
    single = target(1, "single", epoch_astrometry=AL_FILE, max_orbits=1)
    binary = target(2, "binary", epoch_astrometry=AL_FILE, max_orbits=1, priority=True)
    al = compact_example((), (), ())[0]
    data = compact_example((173.,), (1.7,), (.23,))[0]
    vstack([to_native_al(al, single["source_id"]), to_native_al(data, binary["source_id"])]).write(tmp_path / AL_FILE)
    manifest = tmp_path / "targets.jsonl"
    write_json_lines(manifest, [single, binary])
    for fraction in (0., 1.):
        state = tmp_path / f"audit_{fraction}.sqlite"
        run_catalog(manifest, state, screen_min_gain=6., audit_fraction=fraction, period_bounds=(50., 2100.))
        rows, _ = export(state, tmp_path / f"audit_{fraction}.jsonl")
        assert not rows[0]["screen"]["selected"]
        assert rows[0]["screen"]["audit"] is bool(fraction)
        assert rows[0]["catalog_state"] == ("fitted" if fraction else "screen_deferred")
        assert rows[1]["screen"]["status"] == "bypassed"
        assert rows[1]["supported_periods_days"] == pytest.approx([173.], abs=1.)


def test_missing_input_can_arrive_but_used_input_can_not_change(tmp_path):
    path = tmp_path / "source.fits"
    sibling = tmp_path / "replacement.fits"
    product = tmp_path / "export.fits"
    product.symlink_to(path)
    spec = target(2, "binary", epoch_astrometry=product.name, max_orbits=1)
    manifest = tmp_path / "targets.jsonl"
    write_json_lines(manifest, [spec])
    state = tmp_path / "state.sqlite"
    assert run_catalog(manifest, state)["counts"] == {"withheld": 1}
    rows, _ = export(state, tmp_path / "missing.jsonl")
    assert rows[0]["products"]["epoch_astrometry"]["reason"] == "local_product_file_missing"
    to_native_al(compact_example((173.,), (1.7,), (.23,))[0], spec["source_id"]).write(path)
    assert run_catalog(manifest, state, retry_errors=True)["counts"] == {"fitted": 1}
    shutil.copyfile(path, sibling)
    with sibling.open("ab") as stream:
        stream.write(b"changed")
    product.unlink()
    product.symlink_to(sibling)
    with pytest.raises(ChangedInput, match="changed since"):
        run_catalog(manifest, state)


@pytest.mark.parametrize("invalid, message", [
    ({"source_id": float(6000000000000000001)}, "exact"),
    ({"dr3_source_id": "6000000000000000099"}, "reviewed"),
    ({"scene_id": "pair", "representative_id": "6000000000000000066"}, "incompatible"),
    ({"blend_suspected": "true"}, "Boolean"),
])
def test_manifest_rejects_inconsistent_identifiers(tmp_path, invalid, message):
    manifest = tmp_path / "targets.jsonl"
    write_json_lines(manifest, [target(1, "test") | invalid])
    with pytest.raises(ValueError, match=message):
        run_catalog(manifest, tmp_path / "state.sqlite")


def test_manifest_duplicate_source_and_live_lock(tmp_path):
    manifest = tmp_path / "targets.jsonl"
    state = tmp_path / "state.sqlite"
    write_json_lines(manifest, [target(1, "test"), target(1, "test")])
    with pytest.raises(ValueError, match="duplicate source"):
        run_catalog(manifest, state)
    with (tmp_path / "state.sqlite.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with pytest.raises(ValueError, match="already running"):
            run_catalog(manifest, state)


def test_gaia_rvs_blocks_shared_registration_with_astrometry(tmp_path):
    al, rv, _ = compact_example((173.,), (1.7,), (.23,), include_rv=True)
    spec = target(1, "RVS registration", epoch_astrometry=AL_FILE, max_orbits=1)
    spec["rv"] = dict(rv, source_id=spec["source_id"], source="gaia_rvs", calibration_status="verified",
                      geometry_correction_status="verified")
    to_native_al(al, spec["source_id"]).write(tmp_path / AL_FILE)
    manifest = tmp_path / "targets.jsonl"
    write_json_lines(manifest, [spec])
    state = tmp_path / "state.sqlite"
    run_catalog(manifest, state)
    rows, _ = export(state, tmp_path / "rows.jsonl")
    result, = rows
    assert result["used_products"] == ["epoch_astrometry"]
    assert result["products"]["rv"]["reason"] == "shared_gaia_wavelength_registration_unverified"
    assert result["supported_periods_days"] == pytest.approx([173.], abs=1.)


def test_configured_ccd_covariance_reaches_catalog_fit(tmp_path):
    specs, _, _ = demo(tmp_path)
    ccd = next(spec for spec in specs if spec["cohort"] == "ccd_fixed_clock")
    table = Table.read(tmp_path / ccd["image_options"]["variance_file"])
    direction = np.tile(np.linspace(-1., 1., 18), (len(table), 1))
    table["direction_e_per_mas"] = direction * u.electron/u.mas
    table.remove_column("variance_e2")
    table.write(tmp_path / "fixed_direction.ecsv")
    options = ccd["window_options"]
    options.pop("simulation_provenance")
    options["transit_noise"] = dict(direction_file="fixed_direction.ecsv", sigma_mas=.2,
                                    calibration_id="fixture", provenance="fixed direction for input-path test")
    options["predictive_validation"] = dict(provenance="independent synthetic scene and response")
    manifest = tmp_path / "targets.jsonl"
    write_json_lines(manifest, [ccd])
    state = tmp_path / "state.sqlite"
    assert run_catalog(manifest, state)["counts"] == {"fitted": 1}
    rows, provenance = export(state, tmp_path / "result.jsonl")
    row, = rows
    assert row["used_products"] == ["epoch_image"]
    assert row["window_evidence"]["transit_noise"]["sigma_mas"] == .2
    assert row["ccd_candidate"]["host"] == "star 1"
    assert row["ccd_prediction"]["status"] == "passed"
    assert len(row["ccd_prediction"]["heldout_transit_ids"]) == 20
    assert row["supported_periods_days"] == []
    assert str(tmp_path / "fixed_direction.ecsv") in provenance["inputs"]


def test_covariance_direction_join_is_exact_and_ordered(tmp_path):
    sid = 6000000000000000001
    base = 2**56
    visits = np.array([base+2, base+1, base+1], dtype=np.int64)
    ccd = [2, 3, 2]
    values = np.arange(36, dtype=float).reshape(3, 12)
    table = Table(dict(source_id=np.full(3, sid, np.int64), transit_id=visits, ccd_index=ccd,
                       direction_e_per_mas=values * u.electron/u.mas))
    table.write(tmp_path/"directions.ecsv")
    windows = dict(transit_id=np.array([base+1, base+2], np.int64), ccd_index=[2, 2])
    files = ProductFiles(tmp_path, {})
    options = dict(direction_file="directions.ecsv", sigma_mas=.35,
                   calibration_id="example", provenance="independent synthetic directions")
    noise = files.transit_noise(options, str(sid), windows)
    np.testing.assert_equal(noise["direction_e_per_mas"][:, 0, :], values[[2, 0]])
    with pytest.raises(ValueError, match="missing fixed covariance direction"):
        files.transit_noise(options, str(sid), dict(windows, ccd_index=[2, 4]))
