"""Read local native product shards for the gaiamock3+ catalog runner."""

from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import stat as file_stat

from astropy import units as u
from astropy.table import Table
import numpy as np

from gaiamock3plus.gaiamock_observations import _identifier_column, _source_identifier
from gaiamock3plus.gaiamock_orbits import EclipseEphemeris, Orbit
from gaiamock3plus.sample_fit.empirical_lsf import load_calibration


ARCHIVE_PRODUCTS = (
    "epoch_astrometry", "epoch_image", "rvs_single", "rvs_double", "rvs_transit_description", "rvs_epoch_spectrum",
)
FINISHED_DOWNLOADS = ("ready", "missing", "unavailable")
RETRYABLE_DOWNLOADS = ("pending", "failed", "invalid", "budget")


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def source_id(value):
    return str(_source_identifier(value))


def validate_counterpart(review, sid, dr3_id=None):
    if (not isinstance(review, dict) or review.get("reviewed_dr4_source_id") is None
            or source_id(review["reviewed_dr4_source_id"]) != sid
            or not isinstance(review.get("review_evidence"), str) or not review["review_evidence"].strip()):
        raise ValueError("the DR3 counterpart review must identify this exact DR4 source")
    if dr3_id is not None and source_id(review.get("dr3_source_id")) != dr3_id:
        raise ValueError("the counterpart review belongs to another DR3 source")


def read_archive_receipt(path, sid, product, evidence):
    return validate_archive_receipt(json.loads(path.read_text()), sid, product, evidence)


def validate_archive_receipt(record, sid, product, evidence):
    if (not isinstance(record, dict) or record.get("version") != 1
            or record.get("source_id") != sid or record.get("product") != product
            or record.get("evidence") != evidence
            or record.get("status") not in FINISHED_DOWNLOADS + RETRYABLE_DOWNLOADS):
        raise ValueError("archive receipt identity or version does not match the target")
    digest = record.get("sha256")
    if digest is not None or record["status"] == "ready":
        if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise ValueError("archive receipt needs a valid payload checksum")
    if record["status"] == "ready" and (type(record.get("rows")) is not int or record["rows"] <= 0):
        raise ValueError("ready archive product must have a positive row count")
    return record


def json_safe(value):
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, np.generic):
        return json_safe(value.item())
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


class ChangedInput(RuntimeError):
    """A file already used by the run changed."""


class ProductFiles:
    """Cache a bounded number of shared tables and retain file digests."""

    def __init__(self, directory, fingerprints, table_cache=3):
        self.directory = directory
        self.fingerprints = dict(fingerprints)
        self.new_fingerprints = {}
        self._verified = {}
        self._tables = lru_cache(maxsize=table_cache)(self._read_table)
        self._responses = lru_cache(maxsize=2)(load_calibration)

    def verify_previous(self):
        for saved in tuple(self.fingerprints):
            self.check(saved)

    def check(self, filename):
        if not isinstance(filename, (str, Path)) or not str(filename).strip():
            raise ValueError("product paths must be nonempty")
        # Keep the logical path so a repointed symlink cannot silently mix
        # products across a resumed run.
        path = Path(os.path.abspath(self.directory / filename))
        key = str(path)
        expected = self.fingerprints.get(key)
        try:
            stat = path.stat()
            if not file_stat.S_ISREG(stat.st_mode):
                raise OSError(f"not a product file: {path}")
        except OSError as error:
            if expected is not None:
                raise ChangedInput(f"previously used product is unreadable: {path}") from error
            raise
        stamp = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
        if key in self._verified:
            if self._verified[key] != stamp:
                raise ChangedInput(f"product changed during this run: {path}")
        else:
            digest = file_sha256(path)
            if expected is not None and digest != expected:
                raise ChangedInput(f"product changed since the previous run: {path}")
            self._verified[key] = stamp
            self.fingerprints[key] = digest
            if expected is None:
                self.new_fingerprints[key] = digest
        return path

    @staticmethod
    def _read_table(path):
        table = Table.read(path)
        if 'source_id' not in table.colnames:
            raise ValueError(f"missing source_id column in {path}")
        ids = _identifier_column(table, "source_id")
        order = np.argsort(ids, kind="stable")
        return table, order, ids[order]

    def rows(self, filename, sid):
        path = self.check(filename)
        table, order, ids = self._tables(path)
        self.check(path)
        value = _source_identifier(sid)
        first = np.searchsorted(ids, value)
        last = np.searchsorted(ids, value, side="right")
        return table[order[first:last]], str(path)

    def archive_product(self, filename, sid, product, evidence, *, load_rows):
        """Read a prepared product when the route needs its rows."""
        receipt = self.directory / filename
        try:
            record = read_archive_receipt(receipt, sid, product, evidence)
        except FileNotFoundError:
            return None, dict(status="pending", reason="download_pending", origin=str(receipt))
        status = record["status"]
        digest = record.get("sha256")
        if status in FINISHED_DOWNLOADS:
            receipt = self.check(receipt)
            if read_archive_receipt(receipt, sid, product, evidence) != record:
                raise ChangedInput(f"archive receipt changed during reading: {receipt}")
            self.check(receipt)
        if status in FINISHED_DOWNLOADS and digest is not None:
            path = self.check(receipt.parent.parent / "blobs" / digest)
            if self.fingerprints[str(path)] != digest:
                raise ChangedInput(f"archive payload does not match its receipt: {path}")
        if status != "ready" or not load_rows:
            return None, record
        if evidence == "prerelease":
            table, _ = self.rows(path, sid)
        else:
            from gaiamock3plus.gaiamock_archive import read_product

            table = read_product(path, sid, product)
            self.check(path)
        if len(table) != record["rows"]:
            raise ValueError("archive product row count changed since preparation")
        return table, dict(record, origin=str(path))

    def read_json(self, spec):
        if isinstance(spec, dict):
            return spec
        return json.loads(self.check(spec).read_text())

    def window_options(self, spec):
        options = dict(spec or {})
        path = options.pop("lsf_calibration", None)
        offsets = options.pop("calibration_offsets", None)
        provenance = options.pop("calibration_provenance", None)
        if path is not None:
            if any(name in options for name in ("lsf_model", "responses", "calibration")):
                raise ValueError("choose one CCD response input")
            calibration = self._responses(self.check(path))
            if offsets is None:
                options["lsf_model"] = calibration["model"]
            else:
                options.update(calibration=calibration, whitened_offsets=offsets,
                               calibration_provenance=provenance)
        elif offsets is not None or provenance is not None:
            raise ValueError("CCD calibration probes require lsf_calibration")
        # JSON stores vectors. The line-spread implementation uses ndarray
        # indexing for the field-dependent profiles.
        if "lsf_model" in options:
            model = dict(options["lsf_model"])
            for name in ("nu", "nominal", "nominal_fov", "modes"):
                if name in model:
                    model[name] = np.asarray(model[name], dtype=float)
            if ("nominal" in model and model.get("n_modes") == 0
                    and model.get("modes", np.empty((0,))).size == 0):
                model["modes"] = np.empty((0, np.asarray(model["nominal"]).size))
            options["lsf_model"] = model
        return options

    def image_options(self, spec, sid):
        if spec is None:
            return None
        options = dict(spec)
        variance = options.pop("variance_file", None)
        if variance is not None:
            if "read_noise_e" in options or "noise_model" in options:
                raise ValueError("choose external CCD variances or the explicit count-based approximation")
            by_ccd = self._ccd_values(variance, sid, "variance_e2", u.electron**2, positive=True)

            def variance_provider(context):
                key = (context["transit_id"], context["ccd_index"])
                if key not in by_ccd:
                    raise ValueError("missing independent sample variance for this transit and CCD")
                return by_ccd[key]

            options["variance_provider"] = variance_provider
        return options

    def _ccd_values(self, filename, sid, column, expected_unit, *, positive=False):
        table, _ = self.rows(filename, sid)
        transits = _identifier_column(table, "transit_id")
        indices = np.asarray(table["ccd_index"])
        values = np.ma.asarray(table[column])
        unit = table[column].unit
        if unit is not None and unit != expected_unit:
            raise ValueError(f"{column} requires {expected_unit}")
        if (indices.ndim != 1 or indices.dtype.kind not in "iu"
                or np.any(np.ma.getmaskarray(table["ccd_index"]))
                or np.any((indices < 2) | (indices > 9)) or values.ndim != 2
                or np.any(np.ma.getmaskarray(values)) or not np.all(np.isfinite(values))
                or positive and not np.all(values > 0)):
            raise ValueError(f"invalid {column} CCD sample rows")
        keys = list(zip(transits, indices))
        if len(set(keys)) != len(keys):
            raise ValueError(f"duplicate {column} rows for a transit and CCD")
        return dict(zip(keys, values))

    def transit_noise(self, spec, sid, windows):
        settings = dict(spec)
        direction = self._ccd_values(settings.pop("direction_file"), sid,
                                     "direction_e_per_mas", u.electron/u.mas)
        keys = list(zip(windows["transit_id"], windows["ccd_index"]))
        if any(key not in direction for key in keys):
            raise ValueError("missing fixed covariance direction for a retained transit and CCD")
        return dict(settings, direction_e_per_mas=np.asarray([direction[key] for key in keys])[:, None, :])


def read_anchor(spec):
    if spec is None:
        return None
    values = dict(spec)
    kind = values.pop("kind", None)
    if kind == "eclipse":
        if values.get("time_reference") is None:
            raise ValueError("eclipse timing must declare its barycentric time reference")
        return EclipseEphemeris(**values)
    if kind == "keplerian":
        return Orbit(**values)
    raise ValueError("inner_orbit kind must be 'eclipse' or 'keplerian'")
