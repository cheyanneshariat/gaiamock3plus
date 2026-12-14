"""Run a resumable gaiamock3+ catalog from local native product files."""

import argparse
from collections import Counter
from contextlib import closing, contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import platform
import sqlite3
import tempfile
from time import perf_counter

import astropy
import numpy as np
import scipy

from gaiamock3plus import gaiamock as gm
from gaiamock3plus.gaiamock_catalog_fit import fit_catalog_target
from gaiamock3plus.gaiamock_catalog_inputs import ARCHIVE_PRODUCTS, RETRYABLE_DOWNLOADS, ProductFiles, file_sha256, json_safe, source_id


_FIELDS = frozenset((
    "source_id", "evidence", "cohort", "scene_id", "representative_id", "dr3_source_id", "identity_review",
    "epoch_astrometry", "epoch_image", "astrometry_options", "image_options", "window_options", "window_model",
    "rv", "paired_rv", "independent_rv_registration", "inner_orbit", "companion_evidence", "method",
    "priority", "blend_suspected", "max_orbits", "fit_options", "archive_products",
))
_SCHEMA_VERSION = 1


def _json(value):
    return json.dumps(json_safe(value), allow_nan=False, separators=(",", ":"), sort_keys=True)


def _target(record):
    if not isinstance(record, dict):
        raise ValueError("expected a JSON object")
    unknown = record.keys() - _FIELDS
    if unknown:
        raise ValueError(f"unknown manifest fields: {sorted(unknown)}")
    sid = source_id(record.get("source_id"))
    spec = dict(record, source_id=sid)
    if spec.get("evidence") not in ("simulation", "prerelease", "dr4"):
        raise ValueError("evidence must declare simulation, prerelease or dr4")
    for name in ("dr3_source_id", "representative_id"):
        if name in spec:
            spec[name] = source_id(spec[name])
    if "dr3_source_id" in spec and not spec.get("identity_review"):
        raise ValueError("a DR3 target needs a reviewed DR4 counterpart")
    for key in ("cohort", "scene_id", "independent_rv_registration"):
        if key in spec and (not isinstance(spec[key], str) or not spec[key].strip()):
            raise ValueError(f"{key} must be a nonempty string")
    for key in ("priority", "blend_suspected"):
        if key in spec and type(spec[key]) is not bool:
            raise ValueError(f"{key} must be a Boolean")
    for name in ("astrometry_options", "image_options", "window_options", "fit_options",
                 "companion_evidence", "inner_orbit"):
        if name in spec and not isinstance(spec[name], dict):
            raise ValueError(f"{name} must be an object")
    if spec.get("rv") is not None and spec.get("paired_rv") is not None:
        raise ValueError("specify either scalar RVs or paired velocities")
    if "archive_products" in spec:
        products = spec["archive_products"]
        if (not isinstance(products, dict) or not products.keys() <= set(ARCHIVE_PRODUCTS)
                or any(not isinstance(path, str) or not path.strip() for path in products.values())):
            raise ValueError("archive_products must map supported product names to receipt paths")
        if any(spec.get(key) is not None for key in products):
            raise ValueError("choose a local file or an archive receipt for each product")
        if spec["evidence"] == "simulation":
            raise ValueError("use local fixture paths for catalog simulations")
    if spec.get("method", "auto") not in ("auto", "astrometry", "windows", "rv"):
        raise ValueError("invalid fitting method")
    if (type(spec.get("max_orbits", 2)) is not int or spec.get("max_orbits", 2) not in (1, 2)):
        raise ValueError("max_orbits must be 1 or 2")
    if "representative_id" in spec:
        if not spec.get("scene_id") or spec["representative_id"] == sid:
            raise ValueError("a linked target needs a scene_id and a different representative_id")
    return spec


def _manifest_records(manifest):
    with manifest.open() as stream:
        for line, value in enumerate(stream, start=1):
            if not value.strip():
                continue
            try:
                spec = _target(json.loads(value))
            except (ValueError, TypeError) as error:
                raise ValueError(f"manifest line {line}: {error}") from error
            yield line, spec


def _build_digest():
    root = Path(__file__).resolve().parent
    paths = sorted(set(root.glob("gaiamock*.py")) | set((root / "sample_fit").glob("*.py"))
                   | {root / "dr4_epoch_image.py"} | set(root.glob("kepler_solve_astrometry*.so"))
                   | set((root / "data").glob("gaia_edr3_lsf*.csv"))
                   | {root / "data" / "main_sequence_mass_MG.txt"})
    content = {str(path.relative_to(root)): file_sha256(path) for path in paths if path.is_file()}
    return hashlib.sha256(_json(content).encode()).hexdigest()


@contextmanager
def _locked_state(state):
    with state.with_name(state.name + ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError(f"this catalog state is already running: {state}") from error
        with closing(sqlite3.connect(state)) as db:
            yield db


def _init_state(db, manifest, settings):
    db.execute("CREATE TABLE IF NOT EXISTS run (id INTEGER PRIMARY KEY CHECK (id = 1), provenance TEXT NOT NULL)")
    metadata = dict(schema_version=_SCHEMA_VERSION, manifest=str(manifest), manifest_sha256=file_sha256(manifest),
                    settings=settings, code_sha256=_build_digest(), python=platform.python_version(),
                    architecture=platform.machine(), numpy=np.__version__, scipy=scipy.__version__,
                    astropy=astropy.__version__)
    previous = db.execute("SELECT provenance FROM run WHERE id = 1").fetchone()
    if previous is not None:
        if previous[0] != _json(metadata):
            raise ValueError("manifest, software or fit settings changed. Use a new state file")
        return
    with db:
        db.execute("CREATE TABLE IF NOT EXISTS inputs (path TEXT PRIMARY KEY, sha256 TEXT NOT NULL)")
        db.execute("""CREATE TABLE IF NOT EXISTS targets (
            line INTEGER PRIMARY KEY, source_id TEXT NOT NULL UNIQUE, scene_id TEXT,
            representative_id TEXT, spec TEXT NOT NULL, result TEXT, state TEXT, retryable INTEGER DEFAULT 0
        )""")
        db.execute("""CREATE UNIQUE INDEX IF NOT EXISTS one_fit_per_declared_scene ON targets(scene_id)
            WHERE scene_id IS NOT NULL AND representative_id IS NULL""")
        db.execute("CREATE INDEX IF NOT EXISTS pending_targets ON targets(line) WHERE state IS NULL")
        for line, spec in _manifest_records(manifest):
            try:
                db.execute("INSERT INTO targets (line,source_id,scene_id,representative_id,spec) VALUES (?,?,?,?,?)",
                           (line, spec["source_id"], spec.get("scene_id"), spec.get("representative_id"), _json(spec)))
            except sqlite3.IntegrityError as error:
                raise ValueError(f"manifest line {line}: duplicate source or multiple representatives of one scene") from error
        invalid = db.execute("""SELECT child.line FROM targets child
            LEFT JOIN targets parent ON child.representative_id = parent.source_id
            WHERE child.representative_id IS NOT NULL AND (parent.source_id IS NULL
               OR parent.representative_id IS NOT NULL OR child.scene_id IS NOT parent.scene_id) LIMIT 1""").fetchone()
        if invalid is not None:
            raise ValueError(f"manifest line {invalid[0]}: missing or incompatible scene representative")
        if db.execute("SELECT 1 FROM targets LIMIT 1").fetchone() is None:
            raise ValueError("the catalog manifest has no targets")
        if file_sha256(manifest) != metadata["manifest_sha256"]:
            raise ValueError("manifest changed during ingestion")
        db.execute("INSERT INTO run (id,provenance) VALUES (1,?)", (_json(metadata),))


def _row(spec, line):
    return dict(source_id=spec["source_id"], evidence=spec["evidence"], cohort=spec.get("cohort"),
                scene_id=spec.get("scene_id"), representative_id=spec.get("representative_id"), manifest_line=line)


def _fit_row(spec, line, files, settings, c_funcs):
    row = _row(spec, line)
    if row["representative_id"] is not None:
        return dict(row, catalog_state="linked_scene", supported_periods_days=())
    try:
        fit = fit_catalog_target(spec, files, settings, c_funcs)
    except (ValueError, TypeError, KeyError, OSError, FloatingPointError, np.linalg.LinAlgError) as error:
        return dict(row, catalog_state="input_or_fit_error", error_type=type(error).__name__, error=str(error),
                    retryable=True)
    if fit.get("reason") == "deferred_by_screen":
        status = "screen_deferred"
    elif fit.get("used_products"):
        status = "fitted"
    else:
        status = "withheld"
    retryable = any(record.get("reason") in ("local_product_file_missing", "variance_file_missing",
                                             "local_velocity_file_missing") for record in fit["products"].values())
    retryable |= any(record["status"] in RETRYABLE_DOWNLOADS
                     for record in fit.get("archive_products", {}).values())
    return dict(row, **fit, catalog_state=status, retryable=retryable)


def run_catalog(manifest, state, *, period_bounds=(10., 10000.), backend="auto", screen_min_gain=None,
                audit_fraction=.1, audit_seed=0, limit=None, table_cache=3, retry_errors=False):
    """Process pending sources. A completed row and its input hashes commit together."""
    started = perf_counter()
    manifest, state = Path(manifest).resolve(), Path(state).resolve()
    if manifest == state:
        raise ValueError("use a different path for catalog state")
    lo, hi = period_bounds
    if (not np.isfinite([lo, hi]).all() or not 0 < lo < hi
            or backend not in ("auto", "python", "native") or not 0 <= audit_fraction <= 1
            or screen_min_gain is not None and (not np.isfinite(screen_min_gain) or screen_min_gain < 0)):
        raise ValueError("invalid catalog bounds, backend, screen threshold or audit fraction")
    if (type(table_cache) is not int or table_cache < 1
            or limit is not None and (type(limit) is not int or limit < 0)):
        raise ValueError("table_cache must be positive and limit must be nonnegative")
    settings = dict(period_bounds=period_bounds, backend=backend, screen_min_gain=screen_min_gain,
                    audit_fraction=audit_fraction, audit_seed=audit_seed)
    with _locked_state(state) as db:
        _init_state(db, manifest, settings)
        fingerprints = dict(db.execute("SELECT path, sha256 FROM inputs"))
        files = ProductFiles(manifest.parent, fingerprints, table_cache)
        files.verify_previous()
        eligible = "(state IS NULL OR retryable=1)" if retry_errors else "state IS NULL"
        c_funcs = None
        processed = 0
        last_line = 0
        while limit is None or processed < limit:
            block = 128 if limit is None else min(128, limit - processed)
            pending = db.execute(f"SELECT line, spec FROM targets WHERE line > ? AND {eligible} ORDER BY line LIMIT ?",
                                 (last_line, block)).fetchall()
            if not pending:
                break
            if c_funcs is None:
                c_funcs = gm.read_in_C_functions()
            for line, value in pending:
                row = _fit_row(json.loads(value), line, files, settings, c_funcs)
                with db:
                    db.executemany("INSERT INTO inputs VALUES (?,?)", files.new_fingerprints.items())
                    db.execute("UPDATE targets SET result=?, state=?, retryable=? WHERE line=?",
                               (_json(row), row["catalog_state"], row.get("retryable", False), line))
                files.new_fingerprints.clear()
                processed += 1
                last_line = line
        counts = Counter({name or "pending": count for name, count in db.execute(
            "SELECT state, count(*) FROM targets GROUP BY state")})
    return dict(state=str(state), processed=processed, counts=dict(counts), wall_s=perf_counter()-started)


def export_catalog(state, output):
    """Export one JSON line per parent target, including unfinished rows."""
    state, output = Path(state).resolve(), Path(output)
    with closing(sqlite3.connect(state.as_uri() + "?mode=ro", uri=True)) as db:
        db.execute("BEGIN")
        metadata = db.execute("SELECT provenance FROM run WHERE id=1").fetchone()
        if metadata is None:
            raise ValueError("catalog state has no initialized manifest")
        with tempfile.NamedTemporaryFile(mode="w", dir=output.parent, delete=False) as stream:
            staging = Path(stream.name)
        try:
            with staging.open("w") as stream:
                for line, spec, result in db.execute("SELECT line,spec,result FROM targets ORDER BY line"):
                    value = result if result is not None else _json(dict(_row(json.loads(spec), line), catalog_state="pending"))
                    stream.write(value + "\n")
            os.link(staging, output)
        finally:
            staging.unlink()
        return dict(provenance=json.loads(metadata[0]), inputs=dict(db.execute("SELECT path,sha256 FROM inputs")))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="fit pending targets or resume an existing run")
    run.add_argument("manifest", type=Path)
    run.add_argument("state", type=Path)
    run.add_argument("--period-bounds", type=float, nargs=2, default=(10., 10000.), metavar=("MIN", "MAX"))
    run.add_argument("--backend", choices=("auto", "native", "python"), default="auto")
    run.add_argument("--screen-min-gain", type=float, help="enable a trial screening threshold")
    run.add_argument("--audit-fraction", type=float, default=.1, help="fraction of screen rejects to fit")
    run.add_argument("--audit-seed", type=int, default=0)
    run.add_argument("--limit", type=int, help="maximum number of pending rows to process this call")
    run.add_argument("--table-cache", type=int, default=3, help="number of native table shards cached in memory")
    run.add_argument("--retry-errors", action="store_true")
    export = commands.add_parser("export", help="write catalog rows and print the provenance record")
    export.add_argument("state", type=Path)
    export.add_argument("output", type=Path)
    args = parser.parse_args(argv)
    options = vars(args)
    if options.pop("command") == "run":
        result = run_catalog(**options)
    else:
        result = export_catalog(**options)
    print(_json(result))


if __name__ == "__main__":
    main()
