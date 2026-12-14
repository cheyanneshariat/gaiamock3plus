from astropy import units as u
from astropy.io.votable import from_table
from astropy.io.votable.tree import Info
from astropy.table import Table
import numpy as np
import pytest

from gaiamock3plus.examples.dr4_identity import audit_counterpart, counterpart_query, review_export


DR3 = 1457486023639239297
DR4 = 1457486023639239296
OTHER_DR4 = DR4 + 1


def crossmatch():
    return Table(dict(dr3_source_id=np.array([DR3, DR3, DR3 + 2, DR3 + 3], dtype=np.int64),
                      source_id=np.array([DR4, OTHER_DR4, DR4, DR4 + 3], dtype=np.int64),
                      angular_distance=[0.013, 0.090, 0.1, 0.005] * u.arcsec,
                      magnitude_difference=[0.02, 0.4, 0.03, 0.04] * u.mag,
                      proper_motion_propagation=[True, True, False, False],
                      probable_match=[True, False, False, True]))


def test_query_includes_reverse_neighbours_and_preserves_id():
    query = counterpart_query(str(DR3))
    assert f"m.dr3_source_id = {DR3}" in query
    assert "n.source_id IN" in query
    assert "probable_match =" not in query
    with pytest.raises(ValueError, match="exact"):
        counterpart_query(float(DR3))


def test_split_or_shared_counterpart_requires_review():
    table = crossmatch()
    candidates = audit_counterpart(table, str(DR3))
    assert candidates["crossmatch_status"] == "multiple_neighbours"
    assert candidates["reviewed_dr4_source_id"] is None
    assert [row["dr4_source_id"] for row in candidates["candidates"]] == [str(DR4), str(OTHER_DR4)]
    first = candidates["candidates"][0]
    assert first["other_dr3_source_ids"] == [str(DR3 + 2)]
    assert first["angular_distance_mas"] == pytest.approx(13.)
    assert first["probable_match"] is True
    assert audit_counterpart(table[[0, 2]], DR3)["crossmatch_status"] == "multiple_neighbours"
    sole = audit_counterpart(table, DR3 + 3)
    assert sole["crossmatch_status"] == "one_candidate_to_review"
    assert sole["reviewed_dr4_source_id"] is None
    assert audit_counterpart(table, DR3 + 4)["crossmatch_status"] == "no_rows_for_dr3_id"
    with pytest.raises(ValueError, match="review evidence"):
        audit_counterpart(table, DR3, confirmed_id=DR4)
    with pytest.raises(ValueError, match="absent"):
        audit_counterpart(table, DR3, confirmed_id=DR4 + 3, evidence="resolved imaging")


def test_float_and_duplicate_id_columns_refused():
    table = crossmatch()
    with pytest.raises(ValueError, match="duplicate"):
        audit_counterpart(table[[0, 0]], DR3)
    table["source_id"] = np.array(table["source_id"], dtype=float)
    with pytest.raises(ValueError, match="64-bit integers"):
        audit_counterpart(table, DR3)


def test_original_tap_document_and_truncation(tmp_path):
    path = tmp_path / "match.xml"
    document = from_table(crossmatch())
    tap = document.resources[0]
    tap.infos.append(Info(name="QUERY_STATUS", value="OK"))
    document.to_xml(str(path))
    result = review_export(path, DR3, confirmed_id=str(DR4), evidence="separate synthetic imaging")
    assert result["tap_query_status"] == ["OK"]
    assert len(result["input_sha256"]) == 64
    assert result["reviewed_dr4_source_id"] == str(DR4)
    tap.infos.append(Info(name="QUERY_STATUS", value="OVERFLOW"))
    document.to_xml(str(path))
    with pytest.raises(ValueError, match="OVERFLOW"):
        review_export(path, DR3)
