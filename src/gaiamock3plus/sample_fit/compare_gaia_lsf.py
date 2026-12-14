#!/usr/bin/env python3
'''
Compare Gaia's digitized EDR3 LSF (gaiamock_samples.gaia_lsf, Rowell et al. 2021 Fig. 11) with the module's ASSUMED LSFs at the same
colour: the colour LSF (colour_profile: band-averaged diffraction of a 1.45 m aperture + 20 mas Gaussian, pixel-integrated) and the
colourless reference (pixel_profile). All three are evaluated as per-sample flux fractions L(u) for a source at offset u (pix) from the
sample centre. Prints a markdown table (for sample_fit/README.md) and optionally writes it to a file.

Usage: OMP_NUM_THREADS=1 python3 sample_fit/compare_gaia_lsf.py [OUT.md]
'''
import os
import sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gaiamock3plus import gaiamock_samples as gs


def fwhm(u, y):
    i = int(np.argmax(y))
    h = 0.5 * y[i]
    lo = i
    while y[lo] > h:
        lo -= 1
    hi = i
    while y[hi] > h:
        hi += 1
    a = u[lo] + (h - y[lo]) / (y[lo + 1] - y[lo]) * (u[lo + 1] - u[lo])
    b = u[hi - 1] + (h - y[hi - 1]) / (y[hi] - y[hi - 1]) * (u[hi] - u[hi - 1])
    return b - a


def crb_sigma(L_of_u, n=18):
    '''photon-noise Cramer-Rao bound (pix, for unit total counts) of the position of a source centred in an n-sample window,
    averaged over the sub-sample phase: 1 / sqrt(sum (dL/du)^2 / L) (flux known, no background)'''
    out = []
    for ph in np.linspace(-0.5, 0.5, 11)[:-1]:
        k = np.arange(n) - (n - 1) / 2 + ph
        h = 1e-3
        L = L_of_u(k)
        dL = (L_of_u(k + h) - L_of_u(k - h)) / (2 * h)
        out.append(1 / np.sqrt(np.sum(dL ** 2 / np.maximum(L, 1e-12))))
    return float(np.mean(out))


def stats(L_of_u):
    u = np.arange(-60.0, 60.0 + 1e-9, 0.005)
    y = L_of_u(u)
    m = np.abs(u) <= 9.0
    return dict(peak=y.max(), u_peak=u[np.argmax(y)], fwhm=fwhm(u, y), mean9=np.trapz(u[m] * y[m], u[m]) / np.trapz(y[m], u[m]),
                in9=np.trapz(y[m], u[m]), w=[(float(L_of_u(np.array([-a]))[0]), float(L_of_u(np.array([a]))[0])) for a in (3.0, 5.0, 8.0)],
                crb=crb_sigma(L_of_u))


def main():
    rows = []
    for nu in (1.24, 1.43, 1.72):
        cases = [('Gaia EDR3 FOV1', lambda u, nu=nu: gs.gaia_lsf(u, nu, 1)),
                 ('Gaia EDR3 FOV2', lambda u, nu=nu: gs.gaia_lsf(u, nu, 2)),
                 ('module colour LSF', lambda u, nu=nu: gs.colour_profile(np.asarray(u) * gs.PIX, 0.0, nu))]
        if nu == 1.43:
            cases.append(('module reference (colourless)', lambda u: gs.pixel_profile(np.asarray(u) * gs.PIX, 0.0)))
        for name, f in cases:
            s = stats(f)
            rows.append((nu, name, s))
    lines = ['| nu_eff | LSF | peak [pix^-1] | FWHM [pix] (mas) | mean u, abs(u)<9 [pix] | flux in abs(u)<9 | L(-3), L(+3) | L(-5), L(+5) | '
             'L(-8), L(+8) | CRB sigma [pix] |',
             '|---|---|---|---|---|---|---|---|---|---|']
    for nu, name, s in rows:
        w = ['%.4f, %.4f' % p for p in s['w']]
        lines.append('| %.2f | %s | %.3f | %.3f (%.1f) | %+.3f | %.3f | %s | %s | %s | %.3f |' % (
            nu, name, s['peak'], s['fwhm'], s['fwhm'] * gs.PIX, s['mean9'], s['in9'], w[0], w[1], w[2], s['crb']))
    txt = '\n'.join(lines)
    print(txt)
    if len(sys.argv) > 1:
        with open(sys.argv[1], 'w') as f:
            f.write(txt + '\n')


if __name__ == '__main__':
    main()
