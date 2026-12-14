import json

import pytest

from gaiamock3plus.examples.dr4_batch_audit import summarize_batch


def _write_results(tmp_path, rows):
    path = tmp_path / "catalog_results.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return path


def test_audit_distinguishes_supported_partial_unresolved_and_deferred(tmp_path):
    audited = dict(evidence="dr4", route="along_scan", catalog_state="fitted",
                   screen=dict(status="scored", selected=False, audit=True),
                   supported_periods_days=[])
    rows = [
        dict(audited, cascade_stage="binary_orbit", supported_periods_days=[173.0],
             selected_model="one_orbit_and_acceleration", fit_s=1.0, load_s=0.1, screen_s=0.3),
        dict(audited, cascade_stage="acceleration", orbit_status="trend_without_localized_orbit",
             fit_s=3.0, load_s=0.3, screen_s=0.7),
        dict(audited, cascade_stage="inconclusive", orbit_status="partial_orbit"),
        dict(audited, cascade_stage="single_star", orbit_status="no_localized_orbit"),
        dict(audited, cascade_stage="inconclusive", orbit_status="orbit_unresolved"),
        dict(audited, catalog_state="withheld", reason="no_usable_products"),
        dict(audited, screen=dict(status="scored", selected=False)),
        dict(catalog_state="screen_deferred", screen=dict(status="scored", selected=False, audit=False),
             load_s=0.2, screen_s=0.5, fit_s=0.0001),
        dict(catalog_state="pending"),
        dict(catalog_state="linked_scene"),
    ]
    first_id = 6000000000000000100
    for offset, row in enumerate(rows):
        row["source_id"] = str(first_id + offset)
    # Integer JSON IDs above the exact floating-point range must also survive.
    rows[1]["source_id"] = first_id + 1
    report = summarize_batch(_write_results(tmp_path, rows))
    audit = report["screen_audit"]
    assert report["n_targets"] == 10
    assert report["by_evidence"] == {"dr4": 7, "unknown": 3}
    assert dict(route="along_scan", cascade_stage="acceleration", n=1) in report["by_route_and_stage"]
    assert audit["n_recorded_rejects"] == 8
    assert audit["n_marked_for_audit"] == 6
    assert audit["observed_fraction_marked_for_audit"] == 0.75
    assert audit["n_deferred"] == 1
    assert audit["n_rejects_with_unknown_audit_status"] == 1
    assert audit["n_targets_with_unknown_screen_status"] == 1
    assert audit["n_assessed_audit_outcomes"] == 4
    assert audit["n_with_supported_period"] == 1
    assert audit["n_with_curvature"] == 2
    assert audit["n_with_period_or_curvature"] == 2
    assert audit["outcomes"] == dict(period_only=0, curvature_only=1, period_and_curvature=1,
                                      partial_orbit=1, neither_reported=1, unknown=2)
    assert audit["example_source_ids"]["period_and_curvature"] == [str(first_id)]
    assert audit["example_source_ids"]["curvature_only"] == [str(first_id + 1)]
    assert report["timings"]["load_s"] == pytest.approx(dict(n=3, median_s=0.2, p90_s=0.28))
    assert report["timings"]["screen_s"] == pytest.approx(dict(n=3, median_s=0.5, p90_s=0.66))
    assert report["timings"]["fit_s"] == pytest.approx(dict(n=2, median_s=2.0, p90_s=2.8))


def test_no_screen_rejects_leave_fraction_and_empty_timing_unknown(tmp_path):
    rows = [dict(source_id="6000000000000000100", catalog_state="fitted", load_s=0.1,
                 screen=dict(status="disabled", selected=True, audit=False))]
    report = summarize_batch(_write_results(tmp_path, rows))
    assert report["screen_audit"]["observed_fraction_marked_for_audit"] is None
    assert report["screen_audit"]["n_targets_with_unknown_screen_status"] == 0
    assert report["timings"]["fit_s"] == dict(n=0, median_s=None, p90_s=None)
    assert report["timings"]["load_s"] == dict(n=1, median_s=0.1, p90_s=0.1)


def test_audit_rejects_duplicate_or_inexact_identifier(tmp_path):
    row = dict(source_id="6000000000000000100", catalog_state="pending")
    with pytest.raises(ValueError, match=r":2: duplicate source_id 6000000000000000100"):
        summarize_batch(_write_results(tmp_path, [row, dict(row, source_id=int(row["source_id"]))]))
    with pytest.raises(ValueError, match=r":1: source_id must be an exact positive int64"):
        summarize_batch(_write_results(tmp_path, [dict(row, source_id=float(row["source_id"]))]))
