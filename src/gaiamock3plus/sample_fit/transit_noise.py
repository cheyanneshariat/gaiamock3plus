"""Fixed rank-one sample covariance for each Gaia visit."""

import numpy as np


class TransitNoise:
    """A Gaussian AL offset per visit with a fixed electron response direction.

    The displacement scale and sample derivatives are supplied externally.
    All hypotheses use the same covariance. The derivatives do not change
    with fitted position, LSF, component fluxes or orbital parameters.
    """

    def __init__(self, data):
        noise = data["transit_noise"]
        sigma = float(noise["sigma_mas"])
        derivative = np.ma.asarray(noise["direction_e_per_mas"], dtype=float)
        counts = np.asarray(data["counts"], dtype=float)
        if (derivative.shape != counts.shape or np.any(np.ma.getmaskarray(derivative))
                or not np.all(np.isfinite(derivative)) or not np.any(derivative)
                or not np.isfinite(sigma) or sigma <= 0):
            raise ValueError("need finite sample-offset derivatives and a positive calibrated transit scatter")
        ids = np.asarray(data.get("transit_id"))
        if (ids.shape != (len(counts),) or ids.dtype.kind not in "iu"
                or ids.dtype.itemsize != 8 or np.any(ids <= 0)
                or np.any(ids > np.iinfo(np.int64).max)
                or np.any(np.ma.getmaskarray(data["transit_id"]))):
            raise ValueError("transit covariance needs one exact 64-bit transit ID per window row")
        for key in ("calibration_id", "provenance"):
            if not isinstance(noise.get(key), str) or not noise[key].strip():
                raise ValueError(f"transit covariance requires {key}")
        self.info = dict(kind="fixed_linear_visit_offset", sigma_mas=sigma,
                         calibration_id=noise["calibration_id"], provenance=noise["provenance"])
        self.counts = counts
        self.errors = np.asarray(data["sigma"], dtype=float)
        self.direction = np.asarray(derivative) * sigma
        self.u = self.direction / self.errors
        if not np.all(np.isfinite(self.u)):
            raise ValueError("nonfinite whitened transit covariance direction")
        _, self.group = np.unique(ids, return_inverse=True)
        scale = np.sqrt(1. + self._sum(self.u**2))
        if not np.all(np.isfinite(scale)):
            raise ValueError("unbounded transit covariance")
        self.factor = 1. / (scale * (scale + 1.))

    def _sum(self, values):
        return np.bincount(self.group, weights=np.sum(values, axis=(1, 2)))

    def profile(self, photo, projected):
        """Correct the per-window flux and background and whiten the residuals."""
        white = (self.counts - photo["model"]) / self.errors
        orthogonal = self.u - projected["model"] / self.errors
        denominator = 1. + self._sum(orthogonal**2)
        shift = self._sum(orthogonal * white) / denominator
        by_window = shift[self.group, None]
        model = photo["model"] - projected["model"] * by_window[..., None]
        residual = (self.counts - model) / self.errors
        whitened = residual - self.u * (self.factor * self._sum(self.u * residual))[self.group, None, None]
        coeff = np.stack((projected["counts"], projected["background"]), axis=-1)
        covariance = photo["conditional_covariance"] + (
            coeff[..., :, None] * coeff[..., None, :] / denominator[self.group, None, None, None])
        return dict(photo, model=model, counts=photo["counts"] - projected["counts"] * by_window,
                    background=photo["background"] - projected["background"] * by_window,
                    conditional_covariance=covariance, whitened_residual=whitened)
