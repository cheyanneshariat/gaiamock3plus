"""Prepare a resumable archive download and the matching catalog manifest."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import fcntl
import hashlib
import json
from pathlib import Path
import shutil
from tempfile import NamedTemporaryFile

from astropy.table import Table

from gaiamock3plus.gaiamock_archive import ArchiveRequestError, ProductMissing, ProductTooLarge, download_product, read_product
from gaiamock3plus.gaiamock_catalog import _target
from gaiamock3plus.gaiamock_catalog_inputs import (
    ARCHIVE_PRODUCTS, FINISHED_DOWNLOADS, file_sha256, read_archive_receipt, source_id, validate_counterpart,
    validate_archive_receipt,
)
from gaiamock3plus.gaiamock_observations import _identifier_column, read_epoch_astrometry


MIB = 1024**2


def _target_specs(path, evidence):
    seen = set()
    for line, raw in enumerate(path.read_text().splitlines(), 1):
        raw = raw.strip()
        if not raw or raw.startswith("#"):
            continue
        try:
            spec = json.loads(raw) if raw.startswith("{") else dict(source_id=raw)
            if "archive_products" in spec or spec.setdefault("evidence", evidence) != evidence:
                raise ValueError("the preparation mode assigns archive products and evidence")
            if "identity_review" in spec:
                review = spec["identity_review"]
                if isinstance(review, str):
                    review = json.loads((path.parent / review).read_text())
                spec.setdefault("source_id", review.get("reviewed_dr4_source_id"))
                validate_counterpart(review, source_id(spec["source_id"]),
                                     source_id(spec["dr3_source_id"]) if "dr3_source_id" in spec else None)
                spec["identity_review"] = review
            elif "dr3_source_id" in spec:
                raise ValueError("review the DR3 counterpart with examples.dr4_identity first")
            _resolve_paths(spec, path.parent)
            defaults = [] if spec.get("epoch_astrometry") or spec.get("representative_id") else ["epoch_astrometry"]
            names = spec.pop("products", defaults)
            if (not isinstance(names, list) or any(name not in ARCHIVE_PRODUCTS for name in names)
                    or len(names) != len(set(names))):
                raise ValueError(f"products must list distinct supported names: {', '.join(ARCHIVE_PRODUCTS)}")
            if "epoch_image" in names and "epoch_astrometry" not in names and not spec.get("epoch_astrometry"):
                raise ValueError("CCD windows require epoch_astrometry for the matched observation geometry")
            if names and spec.get("representative_id"):
                raise ValueError("request observations on the scene representative")
            sid = source_id(spec.get("source_id"))
            if sid in seen:
                raise ValueError("duplicate source ID")
            if names:
                spec["archive_products"] = {name: f"receipts/{sid}_{name}.json" for name in names}
            yield _target(spec)
            seen.add(sid)
        except (ValueError, TypeError, AttributeError, OSError) as error:
            raise ValueError(f"target line {line}: {error}") from error


def _resolve_paths(spec, directory):
    """Resolve local auxiliary paths relative to the input list."""
    fields = [(spec, ("epoch_astrometry", "epoch_image", "rv", "paired_rv"))]
    image = spec.get("image_options", {})
    window = spec.get("window_options", {})
    fields.extend([(image, ("variance_file",)), (window, ("lsf_calibration",)),
                   (window.get("transit_noise", {}) or {}, ("direction_file",))])
    for options, keys in fields:
        for key in keys:
            if isinstance(options.get(key), str) and options[key].strip():
                options[key] = str((directory / options[key]).absolute())


def _jsonl(rows):
    return "".join(json.dumps(row, sort_keys=True, allow_nan=False) + "\n" for row in rows)


def _write_text(path, content):
    with NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as output:
        staging = Path(output.name)
        try:
            output.write(content)
            output.close()
            staging.replace(path)
        finally:
            staging.unlink(missing_ok=True)


def _freeze(path, content):
    if path.exists():
        if path.read_text() != content:
            raise ValueError(f"{path.name} changed. Prepare a new directory for the revised inputs")
    else:
        _write_text(path, content)


def _live_record(sid, product, staging, max_bytes, download):
    try:
        request = download(sid, product, staging, max_bytes=max_bytes)
    except ProductMissing as error:
        return dict(status="missing", reason="archive_product_absent",
                    declared_release=getattr(error, "declared_release", None))
    except ProductTooLarge as error:
        staging.unlink(missing_ok=True)
        return dict(status="budget", reason="archive_byte_limit", detail=str(error))
    except ArchiveRequestError as error:
        staging.unlink(missing_ok=True)
        return dict(status="failed", reason="archive_request_failed", detail=str(error))
    if staging.stat().st_size > max_bytes:
        staging.unlink()
        return dict(status="budget", reason="archive_byte_limit")
    try:
        table = read_product(staging, sid, product)
    except ProductMissing as error:
        return dict(status="missing", reason="archive_product_absent", request=request,
                    declared_release=getattr(error, "declared_release", None))
    except ProductTooLarge as error:
        return dict(status="budget", reason="archive_payload_size_limit", detail=str(error), request=request)
    except ValueError as error:
        return dict(status="invalid", reason="archive_payload_invalid", detail=str(error), request=request)
    status = {} if len(table) else {"reason": "archive_has_no_rows_for_source"}
    return dict(status="ready" if len(table) else "missing", rows=len(table), request=request,
                **table.meta.get("gaiamock3plus_archive", {}), **status)


class _Prerelease:
    """Read the bundled-in-one-file June astrometry once per preparation."""

    def __init__(self, path):
        self.path = path
        self.digest = file_sha256(path)
        self.table = None

    def record(self, sid, product, staging, blobs, max_bytes):
        if product != "epoch_astrometry":
            return dict(status="unavailable", reason="product_not_in_prerelease")
        blob = blobs / self.digest
        if not blob.exists():
            if self.path.stat().st_size > max_bytes:
                return dict(status="budget", reason="archive_byte_limit")
            shutil.copyfile(self.path, staging)
            if file_sha256(staging) != self.digest:
                raise ValueError("prerelease input changed during the copy")
            preview = staging
        else:
            preview = blob
        if self.table is None:
            if file_sha256(preview) != self.digest:
                raise ValueError("prerelease cached bytes do not match the original")
            self.table = Table.read(preview, format="votable")
            self.ids = _identifier_column(self.table, "source_id")
        rows = self.table[self.ids == int(sid)]
        provenance = dict(sha256=self.digest, bytes=preview.stat().st_size, rows=len(rows), origin=str(self.path),
                          request=dict(archive="ESA June 2026 prerelease", format="votable"))
        if not len(rows):
            return dict(status="missing", reason="prerelease_has_no_rows_for_source", **provenance)
        try:
            read_epoch_astrometry(rows, sid)
        except ValueError as error:
            return dict(status="invalid", reason="prerelease_astrometry_invalid", detail=str(error), **provenance)
        return dict(status="ready", **provenance)


def _publish_response(receipt, staging, blobs, identity, record):
    if staging.exists():
        digest = record.get("sha256") or file_sha256(staging)
        record.update(sha256=digest, bytes=staging.stat().st_size, payload=f"blobs/{digest}")
        blob = blobs / digest
        if blob.exists():
            if file_sha256(blob) != digest:
                raise ValueError(f"archive cache checksum mismatch: {blob}")
            staging.unlink()
        else:
            # Keep enough provenance to finish publishing after a hard stop.
            _write_text(receipt, _jsonl([dict(identity, status="pending", reason="download_pending",
                                              publishing=record)]))
            staging.replace(blob)
    _write_text(receipt, _jsonl([record]))


def _recover_response(record, receipt, blobs, sid, product, evidence):
    if record["status"] != "pending" or "publishing" not in record:
        return record
    final = validate_archive_receipt(record["publishing"], sid, product, evidence)
    blob = blobs / final["sha256"]
    if not blob.exists():
        return record
    if file_sha256(blob) != final["sha256"]:
        raise ValueError(f"unfinished archive response has a mismatched checksum: {blob}")
    _write_text(receipt, _jsonl([final]))
    return final


def _prepare_requests(specs, directory, prerelease, limit, max_product_bytes, max_cache_bytes, download):
    blobs = directory / "blobs"
    staging = directory / ".download.part"
    staging.unlink(missing_ok=True)
    cached = {blob.name: blob.stat().st_size for blob in blobs.iterdir() if blob.is_file()}
    remaining = max_cache_bytes - sum(cached.values())
    attempted = 0
    checked = set()
    for spec in specs:
        sid, evidence = spec["source_id"], spec["evidence"]
        for product, receipt in spec.get("archive_products", {}).items():
            path = directory / receipt
            identity = dict(version=1, source_id=sid, product=product, evidence=evidence)
            previous = (read_archive_receipt(path, sid, product, evidence) if path.exists()
                        else dict(identity, status="pending", reason="download_pending"))
            previous = _recover_response(previous, path, blobs, sid, product, evidence)
            if previous["status"] in FINISHED_DOWNLOADS:
                digest = previous.get("sha256")
                if digest is not None and digest not in checked:
                    if file_sha256(blobs / digest) != digest:
                        raise ValueError("an archived response changed since download")
                    checked.add(digest)
                yield previous
                continue
            if limit is not None and attempted >= limit:
                yield previous
                continue
            attempted += 1
            allowed = min(max_product_bytes, remaining)
            try:
                if prerelease is not None:
                    record = prerelease.record(sid, product, staging, blobs, allowed)
                elif allowed <= 0:
                    record = dict(status="budget", reason="archive_cache_limit")
                else:
                    record = _live_record(sid, product, staging, allowed, download)
                record = dict(identity, retrieved_utc=datetime.now(timezone.utc).isoformat(), **record)
                if record.get("sha256") is not None:
                    record["payload"] = f"blobs/{record['sha256']}"
                _publish_response(path, staging, blobs, identity, record)
            finally:
                staging.unlink(missing_ok=True)
            digest = record.get("sha256")
            if digest is not None:
                if digest not in cached:
                    cached[digest] = record["bytes"]
                    remaining -= record["bytes"]
            yield record


def prepare_catalog(targets, directory, *, prerelease=None, dry_run=False, limit=None,
                    max_product_bytes=32*MIB, max_cache_bytes=256*MIB, download=download_product):
    """Save an immutable manifest and atomically cache each original archive response."""
    if (type(max_product_bytes) is not int or max_product_bytes <= 0
            or type(max_cache_bytes) is not int or max_cache_bytes <= 0
            or limit is not None and (type(limit) is not int or limit < 0)):
        raise ValueError("byte limits must be positive and the request limit nonnegative")
    targets, directory = Path(targets).absolute(), Path(directory).absolute()
    evidence = "dr4" if prerelease is None else "prerelease"
    specs = list(_target_specs(targets, evidence))
    if not specs:
        raise ValueError("supply at least one Gaia target")
    requested = dict(Counter(product for row in specs for product in row.get("archive_products", {})))
    manifest = directory / "targets.jsonl"
    result = dict(evidence=evidence, n_targets=len(specs), requests=requested, manifest=str(manifest))
    if dry_run:
        return dict(result, dry_run=True)
    preview = _Prerelease(Path(prerelease).absolute()) if prerelease is not None else None
    manifest_text = _jsonl(specs)
    plan = dict(version=1, evidence=evidence, manifest_sha256=hashlib.sha256(manifest_text.encode()).hexdigest(),
                prerelease_sha256=preview.digest if preview else None)
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".prepare.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError("this download directory is already in use") from error
        _freeze(directory / "plan.json", _jsonl([plan]))
        _freeze(manifest, manifest_text)
        (directory / "blobs").mkdir(exist_ok=True)
        (directory / "receipts").mkdir(exist_ok=True)
        rows = list(_prepare_requests(specs, directory, preview, limit, max_product_bytes, max_cache_bytes, download))
        report = directory / "downloads.jsonl"
        _write_text(report, _jsonl(rows))
    return dict(result, counts=dict(Counter(row["status"] for row in rows)), report=str(report))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("targets", type=Path, help="Gaia IDs, one per line, or JSON Lines with data and fit options")
    parser.add_argument("directory", type=Path, help="local output and cache directory")
    parser.add_argument("--prerelease", type=Path, help="existing June ESA epoch astrometry VOTable, offline")
    parser.add_argument("--dry-run", action="store_true", help="check the target list without writing or downloading")
    parser.add_argument("--limit", type=int, help="attempt at most this many pending products in this call")
    parser.add_argument("--max-product-mib", type=int, default=32)
    parser.add_argument("--max-cache-mib", type=int, default=256)
    args = parser.parse_args(argv)
    try:
        result = prepare_catalog(
            args.targets, args.directory, prerelease=args.prerelease, dry_run=args.dry_run, limit=args.limit,
            max_product_bytes=args.max_product_mib*MIB, max_cache_bytes=args.max_cache_mib*MIB,
        )
    except (ValueError, OSError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
