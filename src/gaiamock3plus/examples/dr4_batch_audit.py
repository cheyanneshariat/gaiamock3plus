"""Summarize screening and per-target timings from an exported catalog JSONL."""

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
from statistics import median, quantiles


OUTCOMES = ("period_only", "curvature_only", "period_and_curvature", "partial_orbit",
            "neither_reported", "unknown")
EXAMPLE_LIMIT = 10


def _source_id(value):
    if isinstance(value, str) and value.isascii() and value.isdecimal():
        value = int(value)
    if type(value) is not int or not 0 < value < 2**63:
        raise ValueError("source_id must be an exact positive int64 or decimal string")
    return str(value)


def _finite_number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _audited_outcome(row):
    if row["catalog_state"] != "fitted":
        return "unknown"
    periods = row.get("supported_periods_days")
    has_period = isinstance(periods, list) and bool(periods) and all(
        _finite_number(period) and period > 0 for period in periods
    )
    status = row.get("orbit_status")
    if has_period:
        return "period_and_curvature" if row.get("selected_model") == "one_orbit_and_acceleration" else "period_only"
    if row.get("cascade_stage") == "acceleration" or status == "trend_without_localized_orbit":
        return "curvature_only"
    if status == "partial_orbit":
        return "partial_orbit"
    if status == "no_localized_orbit" and periods == [] and row.get("second_status") != "search_unresolved":
        return "neither_reported"
    return "unknown"


def _timing(values):
    return dict(n=len(values), median_s=median(values) if values else None,
                p90_s=quantiles(values, n=10, method="inclusive")[-1] if len(values) > 1
                else next(iter(values), None))


def summarize_batch(path):
    """Audit the exported targets and keep unknown outcomes in their own counts."""
    seen = set()
    states, evidence, routes, screens = (Counter() for _ in range(4))
    rejects = Counter()
    outcomes = Counter()
    examples = defaultdict(list)
    measurements = {name: [] for name in ("load_s", "screen_s", "fit_s")}
    with Path(path).open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                if not isinstance(row, dict) or not isinstance(row.get("catalog_state"), str):
                    raise ValueError("expected a catalog result with catalog_state")
                sid = _source_id(row.get("source_id"))
                if sid in seen:
                    raise ValueError(f"duplicate source_id {sid}")
            except ValueError as error:
                raise ValueError(f"{path}:{line_number}: {error}") from error
            seen.add(sid)
            state = row["catalog_state"]
            states[state] += 1
            evidence[row.get("evidence") or "unknown"] += 1
            routes[row.get("route"), row.get("cascade_stage")] += 1
            screen = row.get("screen") or {}
            screens[screen.get("status") or "missing"] += 1
            for name, values in measurements.items():
                value = row.get(name)
                if _finite_number(value) and value >= 0 and (name != "fit_s" or state == "fitted"):
                    values.append(value)

            if state == "screen_deferred":
                rejects["deferred"] += 1
            elif screen.get("selected") is False:
                if screen.get("audit") is True:
                    rejects["marked_for_audit"] += 1
                    outcome = _audited_outcome(row)
                    outcomes[outcome] += 1
                    if len(examples[outcome]) < EXAMPLE_LIMIT:
                        examples[outcome].append(sid)
                else:
                    rejects["audit_status_unknown"] += 1
            elif screen.get("selected") is not True and state != "linked_scene":
                rejects["screen_status_unknown"] += 1

    if not seen:
        raise ValueError(f"{path}: no catalog results")
    audited = rejects["marked_for_audit"]
    n_rejects = audited + rejects["deferred"] + rejects["audit_status_unknown"]
    return dict(
        scope="Exported targets only. The audit fraction describes recorded screen rejects in this file. "
              "Survey completeness requires separate validation.",
        n_targets=len(seen), by_catalog_state=dict(states), by_evidence=dict(evidence),
        by_route_and_stage=[dict(route=route, cascade_stage=stage, n=count)
                            for (route, stage), count in sorted(routes.items(), key=lambda item: str(item[0]))],
        by_screen_status=dict(screens),
        timing_scope="Recorded load and screen durations include dispatch. Fit durations count fitted rows only. "
                     "Percentiles use linear interpolation.",
        timings={name: _timing(values) for name, values in measurements.items()},
        screen_audit=dict(
            n_recorded_rejects=n_rejects, observed_fraction_marked_for_audit=audited / n_rejects if n_rejects else None,
            n_marked_for_audit=audited, n_deferred=rejects["deferred"],
            n_rejects_with_unknown_audit_status=rejects["audit_status_unknown"],
            n_targets_with_unknown_screen_status=rejects["screen_status_unknown"],
            n_assessed_audit_outcomes=audited - outcomes["unknown"],
            n_with_supported_period=outcomes["period_only"] + outcomes["period_and_curvature"],
            n_with_curvature=outcomes["curvature_only"] + outcomes["period_and_curvature"],
            n_with_period_or_curvature=sum(outcomes[key] for key in OUTCOMES[:3]),
            outcomes={key: outcomes[key] for key in OUTCOMES},
            example_source_ids={key: examples[key] for key in OUTCOMES if examples[key]},
            example_limit_per_outcome=EXAMPLE_LIMIT,
            curvature_definition="Reported acceleration, alone or with a supported period. "
                                 "Partial orbital arcs have a separate outcome.",
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, help="JSONL from the catalog export command")
    args = parser.parse_args()
    try:
        audit = summarize_batch(args.results)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(audit, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
