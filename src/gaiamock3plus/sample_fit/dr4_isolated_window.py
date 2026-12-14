"""Opt-in DR4 model of isolated, ungated 1D AF2--9 windows at G=13--19.

The input AL position is in the local plane of the released epoch astrometry.
The pixel centres are the released geometric coordinates in that same frame.
The transfer was trained on isolated stars and checked on different stars.
"""
from pathlib import Path
import numpy as np

from .dr4_line_response import DetectorLineLSF, DetectorLines, interpolate

DATA = Path(__file__).resolve().parents[1] / "data"


class IsolatedWindowDR4:
    """Predict native samples or register a fitted photocentre in mas.

    Required metadata are row, ccd, fov, mu (AC pixels), year (Julian),
    g_mag, nu (effective wavenumber in inverse microns), rate (AC pixels/s),
    ac_offset (calculated AC position minus window centre, in half-window
    widths), ci (TDI periods since charge injection) and pitch (mas/sample).
    Flux and sky are electrons per CCD and per sample, respectively.
    """

    def __init__(self, window_class):
        if window_class not in ("wc1", "wc2"):
            raise ValueError("Expected wc1 or wc2")
        self.wc = window_class
        if self.wc == "wc1":
            self.profile = DetectorLines("wc1", DATA / "dr4_bright_psf_v1.npz", DATA / "dr4_wc1_isolated_lsf_v1.npz")
        else:
            self.profile = DetectorLineLSF("wc2", version=2)
        with np.load(DATA / "dr4_isolated_window_v1.npz", allow_pickle=False) as data:
            self.model = {key[len(self.wc) + 1:]: data[key] for key in data if key.startswith(self.wc + "_")}
        self.n_samples = 18 if self.wc == "wc1" else 12

    @classmethod
    def from_faint_response(cls, profile):
        """Use the frozen faint WC2 registration with its baseline shape."""
        if profile.wc != "wc2":
            raise ValueError("The frozen faint registration is available for WC2")
        instance = cls("wc2")
        with np.load(profile.reference_dir / "wc2_al_registration.npz", allow_pickle=False) as data:
            if data["shape_stage"].item() != profile.stage:
                raise ValueError("WC2 shape and centroid registration do not match")
            instance.model = {key: data[key] for key in data.files if key != "shape_stage"}
        instance.profile = profile.base
        return instance

    def _prepare(self, pixel_al, position, meta):
        x = np.asarray(pixel_al, dtype=float)
        if x.ndim != 2 or x.shape[1] != self.n_samples or not np.isfinite(x).all():
            raise ValueError("Expected one row of finite native AL sample centres per exposure")
        count = len(x)
        broadcast = lambda value: np.broadcast_to(np.asarray(value, dtype=float), (count,))
        pos = broadcast(position)
        keys = ("row","ccd","fov","mu","year","g_mag","nu","rate","ac_offset","ci","pitch")
        m = {key: broadcast(meta[key]) for key in keys}
        for key in ("row", "ccd", "fov"):
            if not np.isfinite(m[key]).all() or not np.equal(m[key], np.floor(m[key])).all():
                raise ValueError("Invalid detector identifier")
            m[key] = m[key].astype(int)
        for key in ("mu","year","g_mag","nu","rate","pitch"):
            if not np.isfinite(m[key]).all():
                raise ValueError("Missing instrument or source metadata")
        if not (np.isin(m["row"],range(1,8)).all() and np.isin(m["ccd"],range(2,10)).all()
                and np.isin(m["fov"],[1,2]).all() and (m["pitch"]>0).all() and np.isfinite(pos).all()):
            raise ValueError("Invalid detector, sample pitch or position")
        m["unit"] = (m["row"]-1)*16 + 2*(m["ccd"]-2) + m["fov"]-1
        if not self.profile.trained[m["unit"]].all():
            raise ValueError("No calibration for this detector")
        return x, pos, m

    def _offset(self, x, c, m):
        f = m["fov"]-1
        u = m["unit"]
        one = np.ones(len(c))
        colour = np.clip((m["nu"]-1.43)/.2, -3, 3)
        mu = (m["mu"]-983)/983
        slow = np.column_stack([one,colour,(m["g_mag"]-16)/2,mu])
        phase = 2*np.pi*(c-x[:,0])/m["pitch"]
        injections = [np.where(np.isfinite(m["ci"]),np.exp(-np.maximum(m["ci"],0)/tau),0.) for tau in (10,100,2000)]
        fast = np.column_stack([np.sin(phase),np.cos(phase),np.sin(2*phase),np.cos(2*phase),*injections])
        rate = m["rate"]
        dec = np.nan_to_num(m["ac_offset"]).clip(-1,1)
        al = ((c-x.mean(1))/m["pitch"]).clip(-4,4)
        motion = np.column_stack([rate,abs(rate),dec,dec*rate,dec*abs(rate),al,al*rate,rate*mu,rate*colour])
        offset = np.sum(slow*(self.model["field"][f]+self.model["unit"][u]),axis=1)
        offset += np.sum(fast*self.model["phase"][u],axis=1)
        offset += np.sum(motion*self.model["motion"][u],axis=1)
        time = np.clip((m["year"]-2017.5+3)/.35,0,15.9999)
        left = time.astype(int)
        frac = (time-left)[:,None]
        cov = np.column_stack([one,mu,rate,abs(rate),colour])
        for table, idx in [(self.model["unit_time"],u),(self.model["field_time"],f)]:
            effect = (1-frac)*table[idx,left]+frac*table[idx,left+1]
            offset += np.sum(cov*effect,axis=1)
        return offset

    def register(self, pixel_al, fitted_al, **metadata):
        """Position in the published astrometric frame given a fitted native-window centre.

        Fit WC1 with the instance's profile, inverse observed-variance weights and
        free flux and sky. WC2 uses the instance's profile and the released sky.
        """
        x,c,m = self._prepare(pixel_al, fitted_al, metadata)
        return c-self._offset(x,c,m)

    def expected_counts(self, pixel_al, source_al, flux_e, sky_e, **metadata):
        """Mean counts in the native cropped pixels from one isolated source."""
        x,pos,m = self._prepare(pixel_al,source_al,metadata)
        flux,sky = [np.broadcast_to(np.asarray(a,float),(len(pos),)) for a in (flux_e,sky_e)]
        if not np.isfinite(flux+sky).all() or (flux<0).any() or (sky<0).any():
            raise ValueError("Expected finite nonnegative flux and sky")
        c = pos.copy()
        for _ in range(12):
            c = pos+self._offset(x,c,m)
        if np.any(abs(c-self._offset(x,c,m)-pos)>.001):
            raise ValueError("AL registration could not be inverted to one microarcsecond")
        curves = self.profile.curves(**{k:m[k] for k in ("row","ccd","fov","mu","year","nu")},g=m["g_mag"])
        return flux[:,None]*interpolate(self.profile.grid,curves,x-c[:,None])+sky[:,None]

    def within_fitted_range(self, g_mag, nu, year, *, uncertainties=False):
        """Marginal training limits in G, effective wavenumber and year.

        Set uncertainties=True for the stars used to fit the visit interval.
        Correlated colour--magnitude gaps are recorded in the validation table.
        """
        lo,hi=self.model["development_range" if uncertainties else "train_range"]
        g,colour,t=np.broadcast_arrays(g_mag,nu,year)
        return (g>=lo[0])&(g<=hi[0])&(colour>=lo[1])&(colour<=hi[1])&(t>=lo[2])&(t<=hi[2])

    def visit_halfwidth(self, g_mag, nu, probability=.682689):
        """Typical central interval in mas for one isolated visit before trajectory-fit uncertainty."""
        if probability == .682689:
            coef=self.model["sigma"]
        elif probability == .95:
            coef=self.model["interval95"]
        else:
            raise ValueError("Supported nominal coverage probabilities are 0.682689 and 0.95")
        return np.exp(coef[0]+coef[1]*(np.asarray(g_mag)-16)+coef[2]*(np.asarray(nu)-1.43)/.2)
