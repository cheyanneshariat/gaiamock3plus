"""Prepare and review a Gaia DR3-to-DR4 counterpart query before fitting epochs."""

import argparse
import hashlib
import json
from pathlib import Path

from astropy import units as u
from astropy.io.votable import parse
import numpy as np

from gaiamock3plus.gaiamock_observations import _identifier_column, _source_identifier


def counterpart_query(dr3_id):
    """Include every DR3 neighbour of each candidate DR4 source."""
    source = _source_identifier(dr3_id)
    return f"""SELECT n.dr3_source_id, n.source_id, n.angular_distance,
       n.magnitude_difference, n.proper_motion_propagation, n.probable_match
FROM gaiadr4.dr3_neighbourhood AS n
WHERE n.source_id IN (
    SELECT m.source_id FROM gaiadr4.dr3_neighbourhood AS m
    WHERE m.dr3_source_id = {source}
)
ORDER BY n.source_id, n.dr3_source_id"""


def _nullable_measurement(column, index, unit):
    value = column[index]
    if np.ma.is_masked(value):
        return None
    value = float(value)
    if column.unit is not None:
        value = column.unit.to(unit, value)
    return value if np.isfinite(value) else None


def audit_counterpart(table, dr3_id, *, confirmed_id=None, evidence=None):
    """List both directions of the match and record a user's reviewed choice."""
    source = _source_identifier(dr3_id)
    confirmed = None if confirmed_id is None else _source_identifier(confirmed_id)
    if (confirmed is None) != (evidence is None) or (
        evidence is not None and (not isinstance(evidence, str) or not evidence.strip())
    ):
        raise ValueError("a reviewed counterpart requires both a DR4 ID and review evidence")

    names = ("dr3_source_id", "source_id", "angular_distance", "magnitude_difference",
             "proper_motion_propagation", "probable_match")
    missing = set(names).difference(table.colnames)
    if missing:
        raise ValueError(f"crossmatch is missing draft columns {sorted(missing)}")
    before = _identifier_column(table, "dr3_source_id")
    after = _identifier_column(table, "source_id")
    if len(set(zip(before, after))) != len(table):
        raise ValueError("crossmatch has duplicate DR3/DR4 pairs")
    if any(table[name].dtype.kind != "b" for name in names[-2:]):
        raise ValueError("crossmatch flags must be Boolean columns")

    candidates = []
    for i in np.flatnonzero(before == source):
        candidate = after[i]
        competitors = before[(after == candidate) & (before != source)]
        flags = {name: None if np.ma.is_masked(table[name][i]) else bool(table[name][i])
                 for name in names[-2:]}
        candidates.append(dict(dr4_source_id=str(candidate),
                               other_dr3_source_ids=[str(value) for value in sorted(competitors)],
                               angular_distance_mas=_nullable_measurement(table[names[2]], i, u.mas),
                               delta_g_mag=_nullable_measurement(table[names[3]], i, u.mag), **flags))

    if not candidates:
        status = "no_rows_for_dr3_id"
    elif len(candidates) > 1 or candidates[0]["other_dr3_source_ids"]:
        status = "multiple_neighbours"
    else:
        status = "one_candidate_to_review"
    if confirmed is not None and str(confirmed) not in {row["dr4_source_id"] for row in candidates}:
        raise ValueError("reviewed DR4 ID is absent from this DR3 source's candidates")
    return dict(dr3_source_id=str(source), crossmatch_status=status, candidates=candidates,
                reviewed_dr4_source_id=None if confirmed is None else str(confirmed),
                review_evidence=evidence)


def review_export(path, dr3_id, **kwargs):
    """Read the original TAP VOTable and reject errors and truncated results."""
    path = Path(path)
    with path.open("rb") as stream:
        digest = hashlib.sha256(stream.read()).hexdigest()
        stream.seek(0)
        document = parse(stream)
    statuses = [info.value for item in [document, *document.resources]
                for info in item.infos if info.name.upper() == "QUERY_STATUS"]
    if any(status != "OK" for status in statuses):
        raise ValueError(f"TAP crossmatch did not return complete results: {statuses}")
    tables = list(document.iter_tables())
    if len(tables) != 1:
        raise ValueError("expected one TAP result table")
    result = audit_counterpart(tables[0].to_table(use_names_over_ids=True), dr3_id, **kwargs)
    return dict(result, tap_query_status=statuses or None,
                input_path=str(path.resolve()), input_sha256=digest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dr3_id", help="exact Gaia DR3 source ID")
    parser.add_argument("--votable", type=Path, help="local VOTable from the counterpart query")
    parser.add_argument("--confirm-dr4", help="reviewed DR4 counterpart ID")
    parser.add_argument("--evidence", help="coordinates, photometry or other evidence used in review")
    args = parser.parse_args()
    if args.votable is None:
        if args.confirm_dr4 is not None or args.evidence is not None:
            parser.error("counterpart review needs --votable")
        print(counterpart_query(args.dr3_id))
        return
    result = review_export(args.votable, args.dr3_id, confirmed_id=args.confirm_dr4, evidence=args.evidence)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
