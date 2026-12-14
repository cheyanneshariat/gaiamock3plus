"""Conditional AC throughput from the empirical DR4 WC0 pixel response.

Used with a native WC1/WC2 along-scan response. The requested aperture bounds
are signed coordinates relative to the component, in mas. The inferred AC
response is transferred from WC0, gate 0. A closed aperture has zero throughput.
"""
from functools import lru_cache
from pathlib import Path

import numpy as np

AC_PITCH_MAS = 176.8
CALIBRATION = Path(__file__).resolve().parents[1] / "data/dr4_ac_throughput_v1.npz"


def decode_shape(shape_af):
    """AC bounds from the centre of the nominal 12-pixel bin, and active samples."""
    codes = np.asarray(shape_af)
    if not np.issubdtype(codes.dtype, np.integer) or np.any((codes < -128) | (codes > 255)):
        raise ValueError("shape_af must contain native byte codes")
    missing = (codes == -1) | (codes == 255)
    bits = codes.astype(np.uint8)
    offset = np.where(missing, 0, (bits >> 4).astype(int))
    length = np.where(missing, 0, ((bits & 15) + 1).astype(int))
    if np.any(offset + length > 12):
        raise ValueError("shape_af extends beyond the nominal 12 AC pixels")
    return AC_PITCH_MAS * (offset - 6), AC_PITCH_MAS * (offset + length - 6), ~missing


def has_apertures(data):
    return any(key in data for key in ("ac_aperture_lower_mas", "ac_aperture_upper_mas", "dr4_ac_response"))


def sample_area(data):
    """Background collection area relative to the full 12-pixel AC bin."""
    if not has_apertures(data):
        return 1.0
    upper = np.asarray(data['ac_aperture_upper_mas'], float)
    lower = np.asarray(data['ac_aperture_lower_mas'], float)
    return (upper - lower) / (12 * AC_PITCH_MAS)


class AcrossScanThroughput:
    def __init__(self, path=CALIBRATION):
        with np.load(path, allow_pickle=False) as data:
            self.bounds = data["bounds"]
            self.al = data["al"]
            self.nu = data["nu"]
            self.cumulative = data["cumulative"]
            self.supported = data["supported"]

    def prepare(self, *, row, ccd, fov, nu):
        row, ccd, fov, nu = np.broadcast_arrays(row, ccd, fov, nu)
        if row.ndim == 0:
            row, ccd, fov, nu = [v[None] for v in (row,ccd,fov,nu)]
        if not (np.isin(row,np.arange(1,8)).all() and np.isin(ccd,np.arange(2,10)).all()
                and np.isin(fov,[1,2]).all() and np.isfinite(nu).all() and (nu > 0).all()):
            raise ValueError("Invalid AF2–AF9 detector or colour")
        u = ((row.astype(int)-1)*8+ccd.astype(int)-2)*2+fov.astype(int)-1
        if any(v.ndim != 1 for v in (row,ccd,fov,nu)) or not self.supported[u].all():
            raise ValueError("One supported detector per exposure is required")
        d = np.clip((nu-self.nu[0])/(self.nu[-1]-self.nu[0]), 0, 1)
        return PreparedThroughput(self, u, d)

class PreparedThroughput:
    def __init__(self, model, unit, colour):
        self.model = model
        self.unit = unit[:, None]
        self.colour = colour[:, None]

    def _index(self, axis, x):
        pos = (x-axis[0])/(axis[1]-axis[0])
        i = np.floor(np.clip(pos,0,len(axis)-2)).astype(np.intp)
        return i, np.clip(pos-i,0,1)

    def _cdf(self, bound, al_index, al_weight):
        model = self.model
        # Extend down to the previous colour-plane sample with no pixels in
        # the aperture. In this last quarter pixel use a linear continuation.
        p = (bound-model.bounds[0])/(model.bounds[1]-model.bounds[0])
        i, f = self._index(model.bounds, bound)
        j = al_index; g = al_weight
        u = self.unit
        c = self.colour
        t = model.cumulative
        def colour_interpolate(k):
            a = ((1-f)*t[u,k,i,j]+f*t[u,k,i+1,j])*(1-g)
            b = ((1-f)*t[u,k,i,j+1]+f*t[u,k,i+1,j+1])*g
            return a+b
        v = (1-c)*colour_interpolate(0) + c*colour_interpolate(1)
        v *= np.clip(1+p,0,1)
        return np.where(bound>=model.bounds[-1],1.,v)

    def fraction(self, al_offset_mas, lower_ac_mas, upper_ac_mas):
        """Predict the fraction of light accepted by each AL sample's AC crop."""
        a, lo, hi = np.broadcast_arrays(al_offset_mas, lower_ac_mas, upper_ac_mas)
        if a.ndim!=2 or len(a)!=len(self.unit) or not np.isfinite(a+lo+hi).all() or (hi<lo).any():
            raise ValueError("Expected finite (CCD, AL sample) offsets and ordered AC bounds")
        j,g = self._index(self.model.al,a)
        return np.clip(self._cdf(hi,j,g)-self._cdf(lo,j,g),0,1)


@lru_cache(maxsize=1)
def _frozen_throughput():
    return AcrossScanThroughput()


def validate_apertures(data):
    """Check geometry and the attached response for the native 1D likelihood."""
    shape = np.shape(data["counts"])
    if data.get("window", "1d") != "1d" or len(shape) != 3 or shape[-1] not in (12, 18):
        raise ValueError("Native DR4 apertures require one-dimensional WC1 or WC2 samples")
    try:
        lo, hi = [np.asarray(data[k], float) for k in ("ac_aperture_lower_mas", "ac_aperture_upper_mas")]
    except KeyError as error:
        raise ValueError("Supply both native AC aperture bounds") from error
    width = hi - lo
    if (
        lo.shape != shape or hi.shape != shape or not np.isfinite(lo).all() or
        not np.isfinite(hi).all() or (width < 0).any() or
        (width > 12 * AC_PITCH_MAS + 1e-6).any() or
        (np.sum(width > 0, axis=-1) < 3).any()
    ):
        raise ValueError("Native AC bounds need the counts shape and at least three active samples per CCD")
    if data.get("dr4_line_response") is None or data.get("dr4_ac_response") is None:
        raise ValueError("Attach the detector line response and AC throughput before fitting native apertures")
    det = data.get("dr4_instrument")
    if det is None or det.shape != shape[:2] or not {"row", "ccd", "fov"} <= set(det.dtype.names or ()):
        raise ValueError("Native apertures require matched AF detector metadata")
    colours = np.ma.asarray(data.get("nu"), dtype=float).filled(np.nan)
    if colours.shape != (2,) or not np.isfinite(colours).all() or np.any(colours <= 0):
        raise ValueError("Supply two positive finite effective wavenumbers for the native aperture response")


def attach_ac_response(data, response=None):
    """Opt into native apertures after attaching detector-specific line curves."""
    attached = dict(data, dr4_ac_response=_frozen_throughput() if response is None else response)
    validate_apertures(attached)
    limits = attached["dr4_ac_response"].nu[[0, -1]]
    attached["dr4_ac_colour_clipped"] = tuple(
        bool(value < limits[0] or value > limits[1]) for value in attached["nu"]
    )
    return attached


def component_throughput(data, al, ac, star):
    """Return the fraction collected for a component at AL and AC positions in mas."""
    response = data["dr4_ac_response"]
    det = data["dr4_instrument"]
    prepared = response.prepare(**{k: det[k].ravel() for k in ("row", "ccd", "fov")}, nu=data["nu"][star])
    offsets = data["x"] - np.asarray(al)[:, None, None]
    lo = data["ac_aperture_lower_mas"] - np.asarray(ac)[:, None, None]
    hi = data["ac_aperture_upper_mas"] - np.asarray(ac)[:, None, None]
    width = offsets.shape[-1]
    return prepared.fraction(offsets.reshape(-1, width), lo.reshape(-1, width),
                             hi.reshape(-1, width)).reshape(offsets.shape)
