from io import BytesIO
import json
from pathlib import Path

import pytest
from astropy.table import Table

from gaiamock3plus.examples import dr4_catalog_demo
from gaiamock3plus import gaiamock_prepare
from gaiamock3plus.gaiamock_archive import ArchiveRequestError
from gaiamock3plus.gaiamock_catalog import export_catalog, run_catalog
from gaiamock3plus.gaiamock_catalog_inputs import ChangedInput, file_sha256
from gaiamock3plus.gaiamock_prepare import prepare_catalog
from gaiamock3plus.orbit_examples import compact_example
from gaiamock3plus.sample_fit.native_example import to_native_al


FIRST = "6000000000000010128"
OTHER = "6000000000000010129"


def read_lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def astrometry_bytes(sid):
    data, _, _ = compact_example((173.,), (1.7,), (.23,))
    stream = BytesIO()
    to_native_al(data, sid).write(stream, format="votable", tabledata_format="binary2")
    return stream.getvalue()


def test_prerelease_download_and_fit_resume(tmp_path):
    preview = tmp_path / "pre.xml"
    preview.write_bytes(astrometry_bytes(FIRST))
    directory = tmp_path / "prepared"
    targets = tmp_path / "ids.txt"
    targets.write_text(FIRST + "\n" + json.dumps(
        dict(source_id=OTHER, products=["epoch_astrometry", "epoch_image"], method="windows")) + "\n")
    plan = prepare_catalog(targets, directory, prerelease=preview, dry_run=True)
    assert not directory.exists()
    assert plan["requests"] == {"epoch_astrometry": 2, "epoch_image": 1}
    def no_download(*args, **kwargs):
        pytest.fail("prerelease mode used the network")
    partial = prepare_catalog(targets, directory, prerelease=preview, limit=1, download=no_download)
    assert partial["counts"] == {"ready": 1, "pending": 2}
    manifest, state = Path(partial["manifest"]), directory / "state.sqlite"
    initial = manifest.read_bytes()
    settings = dict(period_bounds=(50., 2100.), backend="native")
    assert run_catalog(manifest, state, **settings)["counts"] == {"fitted": 1, "withheld": 1}
    complete = prepare_catalog(targets, directory, prerelease=preview, download=no_download)
    assert complete["counts"] == {"ready": 1, "missing": 1, "unavailable": 1}
    assert manifest.read_bytes() == initial
    assert run_catalog(manifest, state, retry_errors=True, **settings)["processed"] == 1
    output = directory / "result.jsonl"
    provenance = export_catalog(state, output)
    first, other = read_lines(output)
    assert first["source_id"] == FIRST
    assert first["supported_periods_days"] == pytest.approx([173.], abs=1.)
    assert other["products"]["epoch_image"]["reason"] == "product_not_in_prerelease"
    assert other["products"]["epoch_astrometry"]["reason"] == "prerelease_has_no_rows_for_source"
    assert other["supported_periods_days"] == []
    assert not other["retryable"]
    blob, = (directory / "blobs").iterdir()
    assert blob.read_bytes() == preview.read_bytes()
    assert provenance["inputs"][str(blob)] == file_sha256(preview)
    blob.write_bytes(b"changed")
    with pytest.raises(ChangedInput):
        run_catalog(manifest, state, **settings)
    with pytest.raises(ValueError, match="changed since download"):
        prepare_catalog(targets, directory, prerelease=preview, download=no_download)


def test_mock_archive_wires_retry_and_raw_rvs_stay_separate(tmp_path):
    path = tmp_path / "targets.jsonl"
    path.write_text(json.dumps(dict(source_id=FIRST, products=["epoch_astrometry", "rvs_double"],
                                    max_orbits=1)) + "\n")
    output = tmp_path / "ready"
    al = astrometry_bytes(FIRST)
    product = BytesIO()
    Table(dict(source_id=[int(FIRST)], transit_id=[2**60+7], obs_time_rv=[23.],
               radial_velocity_primary=[4.], radial_velocity_secondary=[-3.])).write(
                   product, format="votable")
    rv = product.getvalue().replace(
        b"<RESOURCE type=\"results\">",
        b'<RESOURCE type="results"><INFO name="QUERY_STATUS" value="OK"/>')
    calls = []

    def transport(sid, name, staging, *, max_bytes):
        assert sid == FIRST
        calls.append(name)
        if calls == ["epoch_astrometry"]:
            raise ArchiveRequestError("service unavailable")
        content = {"epoch_astrometry": al, "rvs_double": rv}[name]
        assert len(content) < max_bytes
        staging.write_bytes(content)
        return dict(endpoint="test archive", format="votable")

    first = prepare_catalog(path, output, download=transport)
    assert first["counts"] == {"failed": 1, "ready": 1}
    manifest = Path(first["manifest"])
    state = output / "state.sqlite"
    settings = dict(period_bounds=(50., 2100.))
    assert run_catalog(manifest, state, **settings)["counts"] == {"withheld": 1}
    after = prepare_catalog(path, output, download=transport)
    assert after["counts"] == {"ready": 2}
    assert calls == ["epoch_astrometry", "rvs_double", "epoch_astrometry"]
    prepare_catalog(path, output, download=lambda *a, **k: pytest.fail("completed data downloaded twice"))
    assert run_catalog(manifest, state, retry_errors=True, **settings)["counts"] == {"fitted": 1}
    rows = output / "result.jsonl"
    export_catalog(state, rows)
    result, = read_lines(rows)
    assert result["used_products"] == ["epoch_astrometry"]
    assert result["products"]["paired_rv"]["status"] == "not_supplied"
    receipt = result["archive_products"]["rvs_double"]
    assert receipt["rows"] == 1 and receipt["status"] == "ready"
    assert (output / receipt["payload"]).read_bytes() == rv
    (output / receipt["payload"]).write_bytes(b"changed")
    with pytest.raises(ChangedInput, match="payload does not match"):
        run_catalog(manifest, output / "new.sqlite", **settings)


def test_invalid_response_is_saved_and_cache_cap_stops_next_request(tmp_path):
    path = tmp_path / "ids.txt"
    path.write_text(FIRST + "\n" + OTHER + "\n")
    output = tmp_path / "ready"
    payload = b"<HTML>service down</HTML>"
    first_response = []

    def transport(sid, name, staging, *, max_bytes):
        assert max_bytes == len(payload)
        first_response.append(sid)
        staging.write_bytes(payload)
        return dict(endpoint="test archive")

    result = prepare_catalog(path, output, max_cache_bytes=len(payload), download=transport)
    first, second = read_lines(Path(result["report"]))
    assert first["status"] == "invalid"
    assert second["reason"] == "archive_cache_limit"
    assert first_response == [FIRST]
    assert (output / first["payload"]).read_bytes() == payload


def test_mock_archive_ccd_samples_wait_for_a_calibrated_response(tmp_path):
    target = dr4_catalog_demo.target(6, "ccd", blend_suspected=True)
    dr4_catalog_demo.add_ccd_case(tmp_path, target)
    products = {name: target.pop(name) for name in ("epoch_astrometry", "epoch_image")}
    target.update(evidence="dr4", products=list(products))
    target["window_options"].pop("lsf_model")
    target["window_options"].pop("simulation_provenance")
    path = tmp_path / "targets.jsonl"
    dr4_catalog_demo.write_json_lines(path, [target])

    def transport(sid, name, staging, *, max_bytes):
        assert sid == target["source_id"]
        table = Table.read(tmp_path / products[name])
        electron_units = {}
        for key in table.colnames:
            if table[key].dtype.kind == "i" and table[key].dtype.itemsize == 1:
                table[key] = table[key].astype("int16")
            unit = str(table[key].unit)
            if "electron" in unit:
                electron_units[key] = unit
                table[key].unit = None
        stream = BytesIO()
        table.write(stream, format="votable", tabledata_format="binary2")
        # The native image unit is absent from Astropy's CDS writer.
        payload = stream.getvalue()
        for key, unit in electron_units.items():
            field = f'name="{key}"'.encode()
            payload = payload.replace(field, field + f' unit="{unit}"'.encode())
        assert len(payload) < max_bytes
        staging.write_bytes(payload)
        return {"endpoint": "test archive"}

    output = tmp_path / "cache"
    prepared = prepare_catalog(path, output, download=transport)
    assert prepared["counts"] == {"ready": 2}
    state, result = output / "state.sqlite", output / "fits.jsonl"
    assert run_catalog(prepared["manifest"], state)["counts"] == {"withheld": 1}
    export_catalog(state, result)
    fit, = read_lines(result)
    assert fit["products"]["epoch_image"]["status"] == "available"
    assert fit["ccd_deblending"] == {"status": "withheld", "reason": "window_response_required"}
    assert fit["used_products"] == [] and fit["supported_periods_days"] == []


def test_target_review_and_frozen_inputs(tmp_path):
    targets = tmp_path / "ids.jsonl"
    cache = tmp_path / "staging"
    review = tmp_path / "review.json"
    review.write_text(json.dumps(dict(dr3_source_id=OTHER, reviewed_dr4_source_id=FIRST,
                                     review_evidence="independent measured coordinates")))
    targets.write_text(json.dumps(dict(dr3_source_id=OTHER, identity_review="review.json")) + "\n")
    results = prepare_catalog(targets, cache, limit=0)
    row, = read_lines(Path(results["manifest"]))
    assert row["source_id"] == FIRST
    assert row["identity_review"]["dr3_source_id"] == OTHER
    targets.write_text(FIRST + "\n")
    with pytest.raises(ValueError, match="new directory"):
        prepare_catalog(targets, cache, limit=0)
    targets.write_text(json.dumps(dict(source_id=OTHER, dr3_source_id=OTHER, identity_review="review.json")))
    with pytest.raises(ValueError, match="exact DR4 source"):
        prepare_catalog(targets, cache, dry_run=True)
    targets.write_text(FIRST + "\n" + FIRST + "\n")
    with pytest.raises(ValueError, match="duplicate source ID"):
        prepare_catalog(targets, cache, dry_run=True)


def test_resume_after_blob_publication_before_receipt_commit(tmp_path, monkeypatch):
    targets = tmp_path / "ids.txt"
    targets.write_text(FIRST + "\n")
    cache = tmp_path / "cache"
    original = gaiamock_prepare._write_text
    payload = astrometry_bytes(FIRST)

    def stop_once(path, content):
        row = json.loads(content)
        if path.parent.name == "receipts" and row.get("status") == "ready":
            raise OSError("interrupted receipt")
        original(path, content)

    def transport(sid, name, staging, *, max_bytes):
        staging.write_bytes(payload)
        return {"endpoint": "test archive"}

    monkeypatch.setattr(gaiamock_prepare, "_write_text", stop_once)
    with pytest.raises(OSError, match="interrupted receipt"):
        prepare_catalog(targets, cache, download=transport, max_cache_bytes=len(payload))
    receipt, = (cache / "receipts").iterdir()
    assert json.loads(receipt.read_text())["status"] == "pending"
    blob, = (cache / "blobs").iterdir()
    assert blob.read_bytes() == payload
    monkeypatch.setattr(gaiamock_prepare, "_write_text", original)
    replay = prepare_catalog(
        targets, cache, limit=0, max_cache_bytes=len(payload),
        download=lambda *a, **k: pytest.fail("already published response requested again"),
    )
    assert replay["counts"] == {"ready": 1}
    assert json.loads(receipt.read_text())["sha256"] == blob.name


def test_bounded_catalog_retry_preserves_rows_beyond_limit(tmp_path):
    targets = tmp_path / "ids.txt"
    targets.write_text(FIRST + "\n" + OTHER + "\n")
    directory = tmp_path / "prepared"
    manifest = Path(prepare_catalog(targets, directory, limit=0)["manifest"])
    state = directory / "state.sqlite"
    before = run_catalog(manifest, state)
    assert before["counts"] == {"withheld": 2}
    assert run_catalog(manifest, state, retry_errors=True, limit=0)["counts"] == before["counts"]
    assert run_catalog(manifest, state, retry_errors=True, limit=1)["counts"] == before["counts"]
