#!/usr/bin/env python3
'''
Digitize Gaia's published, calibrated line spread function (LSF) from the raster figures of

    Rowell, N., Davidson, M., Lindegren, L., et al. 2021, A&A 649, A11 (arXiv:2012.02069),
    "Gaia Early Data Release 3: Modelling and calibration of Gaia's point and line spread functions"

Inputs (the PNGs that `pdfimages -png` extracts from the arXiv PDF; they are NOT in this repository):
    fig11-000.png   Fig. 11: AF2-9 WC1 LSF for nu_eff = 1.24, 1.36, 1.48, 1.60, 1.72 /micron, FOV1 (left) and FOV2 (right) panels,
                    profiles offset vertically by 0.02 for clarity (figure caption)
    fig2-000..003.png  Fig. 2: mean LSF H0 and the first three basis components H1, H2, H3 (panel order confirmed on the rendered page 5)

Outputs: data/gaia_edr3_lsf_digitized.csv (Fig. 11), data/gaia_edr3_lsf_basis_digitized.csv (Fig. 2), a check figure and a text summary
of the digitization checks in the work folder.

Method (per curve):
  1. Axes: the plot frame (long black lines) and the major/minor gridlines (their exact RGB colours) are detected; each gets its data
     value from the tick labels (read by eye from the images and listed in PANELS); a least-squares linear map pixel -> data follows.
  2. Colour membership: every pixel inside the frame is either a pure palette colour (curve, white, gridline, black) or is assigned to
     ONE blend of a curve colour with a background (white, gridline, black, or the curve drawn just below it), the one with the
     smallest RGB residual. The blend fraction is the coverage alpha of that curve in that pixel (the curve below gets 1 - alpha).
     The legend box (the largest black structure inside the frame) is masked.
  3. Line centre: scan columns (where the curve is shallow, |slope| <= 1 in image pixels) and rows (where it is steep). A run of the
     curve's pixels whose two ends border background gives the centre directly. Where the curves overlap, the curve drawn later hides
     one side of the earlier curve's stroke (drawing order = legend order, verified by the visible stroke widths): then the centre is
     the visible clean edge plus or minus half the stroke width (measured from clean runs, and corrected for the slope).
     Per scanline, fragments within 4 px of a wider run of the same colour and slivers narrower than 0.6 px are dropped (three-colour
     blends where the curves overlap); points more than 4 px (times the slope) from a provisional curve are rejected.
       Method A: coverage-weighted centroid / coverage-based sub-pixel edges, colour tolerance 30.
       Method B (independent check): edges where alpha crosses 0.5 (linear interpolation), midpoint, colour tolerance 45.
  4. Resample on a uniform grid of 0.02 pix in u: points sorted in u, duplicates within 0.25 image pixel averaged, linear
     interpolation. u-ranges wider than 0.1 pix without any measured point are flagged as interpolated.
  5. Fig. 11 offsets: curve k (k = 0..4 for nu_eff = 1.24..1.72) is shifted down by 0.02 k as the caption states; the far-wing levels
     are used to check this.

Usage:
    OMP_NUM_THREADS=1 python3 sample_fit/digitize_gaia_lsf.py SOURCE_DIR --work WORK_DIR [--data DATA_DIR]
'''
import argparse
import os
import numpy as np
from PIL import Image
from scipy import ndimage

PIX_MAS = 58.933
WHITE = (255, 255, 255)
GRID_COLOURS = [(221, 204, 221), (238, 229, 238), (246, 242, 246), (230, 216, 230), (233, 223, 233), (234, 223, 234), (239, 232, 239)]
BLACK = (0, 0, 0)
NU = [1.24, 1.36, 1.48, 1.60, 1.72]
FIG11_COLOURS = [(255, 0, 0), (255, 127, 0), (255, 204, 0), (0, 0, 255), (128, 0, 128)]     # legend order = drawing order (bottom to top)
GREEN = (0, 100, 0)

# Axis values, read from the tick labels. y_ref: data value of the bottom frame line; y_major: data step between major gridlines;
# y_top: the labelled value at the top frame line (a check; None if the top frame is not labelled).
PANELS = {
    'fig11_fov1': dict(file='fig11-000.png', cols=(0, 640), xlim=(-10.0, 10.0), y_ref=0.0, y_major=0.1, y_top=None,
                       curves=['nu%.2f' % n for n in NU], colours=FIG11_COLOURS),
    'fig11_fov2': dict(file='fig11-000.png', cols=(640, 1280), xlim=(-10.0, 10.0), y_ref=0.0, y_major=0.1, y_top=None,
                       curves=['nu%.2f' % n for n in NU], colours=FIG11_COLOURS),
    'H0': dict(file='fig2-000.png', cols=(0, 640), xlim=(-10.0, 10.0), y_ref=0.0, y_major=0.1, y_top=0.5, curves=['H0'], colours=[GREEN]),
    'H1': dict(file='fig2-001.png', cols=(0, 640), xlim=(-10.0, 10.0), y_ref=-0.05, y_major=0.05, y_top=0.15, curves=['H1'], colours=[GREEN]),
    'H2': dict(file='fig2-002.png', cols=(0, 640), xlim=(-10.0, 10.0), y_ref=-0.03, y_major=0.01, y_top=0.03, curves=['H2'], colours=[GREEN]),
    'H3': dict(file='fig2-003.png', cols=(0, 640), xlim=(-10.0, 10.0), y_ref=-0.075, y_major=0.025, y_top=0.05, curves=['H3'], colours=[GREEN]),
}
DU = 0.02                     # output grid step (pix)
GAP_PIX = 0.1                 # u-gaps wider than this (pix) without measured points are flagged as interpolated


# ----------------------------------------------------------------------------------------------------------------------------- axes
def load(path):
    return np.array(Image.open(path).convert('RGB')).astype(float)


def _runs_of(mask_1d):
    '''(start, stop) index pairs of the True runs of a boolean 1D array (stop exclusive)'''
    m = np.concatenate([[False], mask_1d, [False]])
    d = np.diff(m.astype(int))
    return list(zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]))


def _line_centres(count, threshold):
    '''centres of groups of adjacent indices whose count exceeds threshold'''
    idx = np.nonzero(count > threshold)[0]
    return [0.5 * (a + b - 1) for a, b in _runs_of(np.isin(np.arange(len(count)), idx))]


def calibrate_axes(img, cfg):
    '''Linear pixel -> data maps for one panel from the frame lines and the gridlines. Returns dict with frame, maps and fit residuals.'''
    c0, c1 = cfg['cols']
    a = img[:, c0:c1]
    black = a.max(-1) < 60
    frame_cols = _line_centres(black.sum(0), 0.8 * black.sum(0).max())
    frame_rows = _line_centres(black.sum(1), 0.8 * black.sum(1).max())
    left, right = frame_cols[0], frame_cols[-1]
    top, bottom = frame_rows[0], frame_rows[-1]
    inner = np.zeros(a.shape[:2], bool)
    inner[int(top) + 2:int(bottom) - 1, int(left) + 2:int(right) - 1] = True
    major = (np.abs(a - (221, 204, 221)).sum(-1) < 3) & inner
    minor = (np.abs(a - (238, 229, 238)).sum(-1) < 3) & inner
    h, w = bottom - top, right - left
    # x: frame edges are the extreme tick labels; gridlines at multiples of 0.5 (minor) and 2 (major)
    sx = (cfg['xlim'][1] - cfg['xlim'][0]) / (right - left)
    xp = [left, right]
    xv = list(cfg['xlim'])
    for m in (major, minor):
        for cpix in _line_centres(m.sum(0), 0.3 * h):
            v = cfg['xlim'][0] + (cpix - left) * sx
            xp.append(cpix)
            xv.append(round(v * 2) / 2)
    bx = np.polyfit(xv, xp, 1)
    # y: bottom frame = y_ref; major gridlines at y_ref + n * y_major
    ymaj = _line_centres(major.sum(1), 0.3 * w)
    spacing = np.median(np.diff(sorted(ymaj + [bottom])))
    yp = [bottom] + ymaj
    yv = [cfg['y_ref']] + [cfg['y_ref'] + round((bottom - r) / spacing) * cfg['y_major'] for r in ymaj]
    by = np.polyfit(yv, yp, 1)
    res_x = np.array(xp) - np.polyval(bx, xv)
    res_y = np.array(yp) - np.polyval(by, yv)
    to_u = lambda px: (np.asarray(px) - bx[1]) / bx[0]
    to_y = lambda py: (np.asarray(py) - by[1]) / by[0]
    return dict(left=left + c0, right=right + c0, top=top, bottom=bottom, c0=c0, bx=bx, by=by, to_u=lambda px: to_u(np.asarray(px) - c0),
                to_y=to_y, n_x=len(xp), n_y=len(yp), rms_x=float(np.sqrt(np.mean(res_x ** 2))), rms_y=float(np.sqrt(np.mean(res_y ** 2))),
                pix_per_u=bx[0], pix_per_y=-by[0], y_top_fit=float(to_y(top)), y_bottom_fit=float(to_y(bottom)))


def label_check(img, cal):
    '''vertical centres of the y tick-label text blobs left of the frame vs. the gridline rows they label (pixels)'''
    c0 = cal['c0']
    left = int(cal['left'])
    strip = img[int(cal['top']) - 12:int(cal['bottom']) + 12, max(c0, left - 60):left - 8]
    dark = strip.sum(-1) < 400
    lab, n = ndimage.label(ndimage.binary_dilation(dark, iterations=2))
    out = []
    for k in range(1, n + 1):
        ys, xs = np.nonzero((lab == k) & dark)
        if len(ys) < 15:
            continue
        yc = 0.5 * (ys.min() + ys.max()) + int(cal['top']) - 12
        v = cal['to_y'](yc)
        out.append((float(v), float(yc)))
    return out


# --------------------------------------------------------------------------------------------------------------- colour membership
def membership(a, colours, tol):
    '''
    Coverage alpha (n_curves, H, W) of each curve colour in the image region a, the pure-colour label of each pixel (index into
    palette = curves + [white] + grids + [black], or -1 for a mixed pixel) and the background of each curve's blend (bgidx).
    A mixed pixel is assigned to ONE decomposition alpha * curve_k + (1 - alpha) * background, background in {white, grids, black, the
    curves adjacent to k in drawing order}, the one with the smallest residual (accepted if < tol). A blend of two curves is ambiguous
    (k over j with alpha = j over k with 1 - alpha); it is assigned to the curve drawn on top, and the curve below gets 1 - alpha.
    '''
    nc = len(colours)
    palette = np.array(list(colours) + [WHITE] + GRID_COLOURS + [BLACK], float)
    dist = np.linalg.norm(a[..., None, :] - palette, axis=-1)
    label = np.where(dist.min(-1) < 12, dist.argmin(-1), -1)
    best_res = np.full(a.shape[:2], np.inf)
    best_a = np.zeros(a.shape[:2])
    best_k = np.full(a.shape[:2], -1)
    best_b = np.full(a.shape[:2], -1)
    for k in range(nc):
        c = palette[k]
        backs = [nc] + list(range(nc + 1, len(palette))) + [j for j in (k - 1,) if j >= 0]     # below k: lower curves only
        for b in backs:
            bc = palette[b]
            d = c - bc
            al = np.clip(((a - bc) @ d) / (d @ d), 0.0, 1.0)
            res = np.linalg.norm(a - bc - al[..., None] * d, axis=-1)
            better = res <= best_res + 1e-6                    # ties go to the later (higher) curve
            best_res = np.where(better, res, best_res)
            best_a = np.where(better, al, best_a)
            best_k = np.where(better, k, best_k)
            best_b = np.where(better, b, best_b)
    mixed = (label < 0) & (best_res < tol)
    alpha = np.zeros((nc,) + a.shape[:2])
    bgidx = np.full((nc,) + a.shape[:2], -1)
    for k in range(nc):
        alpha[k] = np.where(label == k, 1.0, 0.0)
        on = mixed & (best_k == k)
        alpha[k] = np.where(on, best_a, alpha[k])
        bgidx[k] = np.where(on, best_b, bgidx[k])
        under = mixed & (best_b == k)                          # k is the lower curve of a two-curve blend
        alpha[k] = np.where(under, 1.0 - best_a, alpha[k])
        bgidx[k] = np.where(under, best_k, bgidx[k])
    return alpha, label, bgidx


# ----------------------------------------------------------------------------------------------------------------------- line centres
def _occluded(k, nc, end_bg, out_label, out_alpha_higher):
    '''True if the run end of curve k is hidden by something drawn on top: a later curve (index > k) or black (frame, legend)'''
    black = nc + 1 + len(GRID_COLOURS)
    if end_bg > k and (end_bg < nc or end_bg == black):
        return True
    if out_label == black or (0 <= out_label < nc and out_label > k):
        return True
    return out_alpha_higher > 0.3


def scan_line(k, nc, al, lab, bg, al_higher, method, w_scan, edges=False):
    '''
    Runs of curve k along one scanline. al, lab, bg: coverage, pure label, unmixing background along the line; al_higher: max coverage
    of the curves drawn above k. w_scan: expected stroke width along this scan (pixels) or None. Returns a list of
    (centre, width, n_clean_ends) with the centre in pixel-index units along the line (edges=True: two-sided runs only, as
    (centre, width, 2, e_lo, e_hi) with the sub-pixel edges, for the check of the one-sided rule).
    '''
    out = []
    thr = 0.1 if method == 'A' else 0.5
    for s, e in _runs_of(al > thr):
        if al[s:e].max() < 0.6:
            continue                                  # a faint blend only (e.g. the anti-aliased edge of another curve)
        lo_clean = not _occluded(k, nc, bg[s], lab[s - 1] if s > 0 else -1, al_higher[s - 1] if s > 0 else 0.0)
        hi_clean = not _occluded(k, nc, bg[e - 1], lab[e] if e < len(al) else -1, al_higher[e] if e < len(al) else 0.0)
        seg = al[s:e]
        idx = np.arange(s, e)
        if method == 'A':
            width = seg.sum()
            centre_both = (idx * seg).sum() / seg.sum()
            j = 0
            e_lo = s - 0.5
            while j < len(seg) and seg[j] < 0.9:
                e_lo += 1 - seg[j]
                j += 1
            j = len(seg) - 1
            e_hi = e - 0.5
            while j >= 0 and seg[j] < 0.9:
                e_hi -= 1 - seg[j]
                j -= 1
        else:
            a_lo = al[s - 1] if s > 0 else 0.0
            e_lo = s - 1 + (0.5 - a_lo) / max(al[s] - a_lo, 1e-6)
            a_hi = al[e] if e < len(al) else 0.0
            e_hi = e - 1 + (al[e - 1] - 0.5) / max(al[e - 1] - a_hi, 1e-6)
            width = e_hi - e_lo
            centre_both = 0.5 * (e_lo + e_hi)
        if width < 0.6:
            continue                                  # a sliver: anti-aliased edge of another curve mistaken for this colour
        if edges:
            if lo_clean and hi_clean:
                out.append((centre_both, width, 2, e_lo, e_hi))
            continue
        if lo_clean and hi_clean:
            out.append((centre_both, width, 2))
        elif w_scan is not None and lo_clean:
            out.append((e_lo + 0.5 * w_scan, width, 1))
        elif w_scan is not None and hi_clean:
            out.append((e_hi - 0.5 * w_scan, width, 1))
    return out


def _dominant(runs, min_sep=4.0):
    '''keep the widest runs of a scanline and drop smaller runs within min_sep pixels of a kept one (fragments of the same stroke
    produced by three-colour blends where curves overlap)'''
    kept = []
    for r in sorted(runs, key=lambda r: -r[1]):
        if all(abs(r[0] - q[0]) > min_sep for q in kept):
            kept.append(r)
    return kept


def trace_curve(alpha, label, bgidx, k, valid, method, w_perp=None, slope_at=None):
    '''
    Points (x_pix, y_pix, kind) of curve k from column scans (kind 'c') and row scans (kind 'r'). valid: mask of usable pixels.
    w_perp: stroke width perpendicular to the line (None in the first pass: only two-sided runs, and one-sided with width w_perp).
    slope_at(x): provisional slope dy/dx (pixels) used to convert w_perp to the width along the scan.
    '''
    nc = alpha.shape[0]
    al = np.where(valid, alpha[k], 0.0)
    al_hi = alpha[k + 1:].max(0) if k + 1 < nc else np.zeros_like(al)
    pts = []
    H, W = al.shape
    for col in range(W):
        if not al[:, col].any():
            continue
        wsc = None
        if w_perp is not None:
            s = slope_at(col) if slope_at is not None else 0.0
            wsc = w_perp * np.sqrt(1 + s ** 2)
        for c, wd, n in _dominant(scan_line(k, nc, al[:, col], label[:, col], bgidx[k][:, col], al_hi[:, col], method, wsc)):
            pts.append((col, c, 'c', n, wd))
    for row in range(H):
        if not al[row].any():
            continue
        row_runs = _dominant(scan_line(k, nc, al[row], label[row], bgidx[k][row], al_hi[row], method, None))
        for c, wd, n in row_runs:
            pts.append((c, row, 'r', n, wd))
        if w_perp is not None:
            # one-sided row runs need the slope at the run position: redo them with the local width
            for s0, e0 in _runs_of(al[row] > (0.1 if method == 'A' else 0.5)):
                xm = 0.5 * (s0 + e0 - 1)
                s = slope_at(xm) if slope_at is not None else 1e6
                wsc = w_perp * np.sqrt(1 + 1 / max(s ** 2, 1e-12))
                seg = slice(max(s0 - 1, 0), min(e0 + 1, W))
                for c, wd, n in _dominant(scan_line(k, nc, al[row, seg], label[row, seg], bgidx[k][row, seg], al_hi[row, seg], method, wsc)):
                    if n == 1 and all(abs(c + seg.start - q[0]) > 4.0 for q in row_runs):
                        pts.append((c + seg.start, row, 'r', n, wd))
    return pts


def _smooth_curve(x, y, xs, width=3.0):
    '''running median of y(x) on xs (window +-width pixels), NaN where empty'''
    out = np.full(len(xs), np.nan)
    order = np.argsort(x)
    x, y = x[order], y[order]
    for i, v in enumerate(xs):
        lo, hi = np.searchsorted(x, v - width), np.searchsorted(x, v + width)
        if hi > lo:
            out[i] = np.median(y[lo:hi])
    ok = np.isfinite(out)
    return np.interp(xs, xs[ok], out[ok])


def digitize_curve(alpha, label, bgidx, k, valid, method):
    '''
    Three passes: (0) two-sided runs only -> stroke width w_perp; (1) all runs with the width not yet corrected for the slope ->
    provisional curve and slope; (2) all runs with slope-corrected widths, column points where |slope| <= 1 and row points where steeper.
    '''
    p0 = trace_curve(alpha, label, bgidx, k, valid, method)
    p0 = np.array([(x, y, kd == 'c', n, wd) for x, y, kd, n, wd in p0], float)
    clean_cols = p0[(p0[:, 2] == 1) & (p0[:, 3] == 2)]
    # perpendicular stroke width: two-sided column runs where the curve is flat (neighbouring centres within 0.15 px)
    o = np.argsort(clean_cols[:, 0])
    cc = clean_cols[o]
    flat = np.zeros(len(cc), bool)
    flat[1:-1] = (np.abs(cc[2:, 1] - cc[:-2, 1]) < 0.3) & (np.diff(cc[:, 0])[1:] == 1) & (np.diff(cc[:, 0])[:-1] == 1)
    w_perp = float(np.median(cc[flat, 4]))
    # provisional curve from all runs (one-sided ones with the unslanted width) -> slope; the running median handles the mix of
    # column points (good where shallow) and row points (good where steep)
    p1 = trace_curve(alpha, label, bgidx, k, valid, method, w_perp, None)
    p1 = np.array([(x, y) for x, y, kd, n, wd in p1], float)
    xs = np.arange(int(p1[:, 0].min()), int(p1[:, 0].max()) + 1, 1.0)
    yprov = _smooth_curve(p1[:, 0], p1[:, 1], xs, 2.0)
    yprov = ndimage.gaussian_filter1d(yprov, 1.5)
    slope = np.gradient(yprov, xs)
    slope_at = lambda x: float(np.interp(x, xs, slope))
    p2 = trace_curve(alpha, label, bgidx, k, valid, method, w_perp, slope_at)
    keep, spare = [], []
    for x, y, kd, n, wd in p2:
        s = abs(slope_at(x))
        dev = abs(y - np.interp(x, xs, yprov))
        if (kd == 'c' and s <= 1.0) or (kd == 'r' and s > 1.0):
            # reject points far from the provisional curve (other strokes of the same colour, legend remnants)
            if dev > 4.0 * max(s, 1.0):
                continue
            keep.append((x, y, n))
        elif kd == 'c' and n == 2 and dev < 8.0:
            spare.append((x, y, n))
    keep = np.array(keep)
    # sharp extrema (e.g. the minima of H3): the smoothed provisional slope can exceed 1 right at the tip, where only column runs
    # cross the stroke; fill x-gaps wider than 2 px between kept points with two-sided column points
    if spare:
        spare = np.array(spare)
        kx = np.sort(keep[:, 0])
        gaps = np.nonzero(np.diff(kx) > 2.0)[0]
        add = [sp for sp in spare if any(kx[g] < sp[0] < kx[g + 1] for g in gaps)]
        if add:
            keep = np.vstack([keep, np.array(add)])
    # check of the one-sided rule on two-sided runs: (clean edge +- half the slope-corrected width) - (two-sided centre), pixels
    nc = alpha.shape[0]
    al = np.where(valid, alpha[k], 0.0)
    al_hi = alpha[k + 1:].max(0) if k + 1 < nc else np.zeros_like(al)
    test = []
    for col in range(al.shape[1]):
        sl = slope_at(col)
        if abs(sl) <= 1.0 and al[:, col].any():
            wsc = w_perp * np.sqrt(1 + sl ** 2)
            for c, wd, n, lo, hi in scan_line(k, nc, al[:, col], label[:, col], bgidx[k][:, col], al_hi[:, col], method, None, True):
                test += [lo + 0.5 * wsc - c, hi - 0.5 * wsc - c]
    for row in range(al.shape[0]):
        if not al[row].any():
            continue
        for c, wd, n, lo, hi in scan_line(k, nc, al[row], label[row], bgidx[k][row], al_hi[row], method, None, True):
            sl = slope_at(c)
            if abs(sl) > 1.0:
                wsc = w_perp * np.sqrt(1 + 1 / sl ** 2)
                test += [lo + 0.5 * wsc - c, hi - 0.5 * wsc - c]
    test = np.array(test)
    return keep, w_perp, test


def resample(u, y, grid, merge=0.01):
    '''average the points in u-bins of width merge (pix; ~0.26 image px), linear interpolation on grid; flag grid points inside
    gaps > GAP_PIX without points'''
    b = np.floor(u / merge).astype(int)
    keys, inv = np.unique(b, return_inverse=True)
    um = np.bincount(inv, u) / np.bincount(inv)
    ym = np.bincount(inv, y) / np.bincount(inv)
    out = np.interp(grid, um, ym)
    interp = np.zeros(len(grid), bool)
    for i in np.nonzero(np.diff(um) > GAP_PIX)[0]:
        interp |= (grid > um[i]) & (grid < um[i + 1])
    return out, interp, um, ym


def digitize_panel(src, name, cfg, tol_a=30.0, tol_b=45.0):
    img = load(os.path.join(src, cfg['file']))
    cal = calibrate_axes(img, cfg)
    c0, c1 = cfg['cols']
    a = img[:, c0:c1]
    valid = np.zeros(a.shape[:2], bool)
    valid[int(cal['top']) + 1:int(cal['bottom']) + 1, int(cal['left'] - c0) + 1:int(cal['right'] - c0) + 1] = True
    # legend: the largest connected black structure inside the frame (more than 6 px from it)
    black = (a.max(-1) < 60)
    inner = np.zeros_like(valid)
    inner[int(cal['top']) + 6:int(cal['bottom']) - 5, int(cal['left'] - c0) + 6:int(cal['right'] - c0) - 5] = True
    lab, n = ndimage.label(ndimage.binary_dilation(black & inner, iterations=3))
    legend = None
    if n:
        sizes = ndimage.sum(np.ones_like(lab), lab, np.arange(1, n + 1))
        kbig = int(np.argmax(sizes)) + 1
        if sizes[kbig - 1] > 200:
            ys, xs = np.nonzero(lab == kbig)
            legend = (ys.min() - 3, ys.max() + 3, xs.min() - 3, xs.max() + 3)
            valid[legend[0]:legend[1] + 1, legend[2]:legend[3] + 1] = False
    res = dict(cal=cal, legend=legend, curves={})
    for method, tol in (('A', tol_a), ('B', tol_b)):
        alpha, label, bgidx = membership(a, cfg['colours'], tol)
        for k, cname in enumerate(cfg['curves']):
            pts, w_perp, test = digitize_curve(alpha, label, bgidx, k, valid, method)
            u = cal['to_u'](pts[:, 0] + c0)
            y = cal['to_y'](pts[:, 1])
            res['curves'].setdefault(cname, {})[method] = dict(u=u, y=y, n_sides=pts[:, 2], w_perp=w_perp, onesided_test=test, px=pts[:, 0] + c0, py=pts[:, 1])
    return res


# ------------------------------------------------------------------------------------------------------------------------ analysis
def fwhm(u, y):
    '''full width at half maximum by linear interpolation of the outermost half-maximum crossings around the peak'''
    i = int(np.argmax(y))
    h = 0.5 * y[i]
    j = i
    while j > 0 and y[j] > h:
        j -= 1
    lo = u[j] + (h - y[j]) / (y[j + 1] - y[j]) * (u[j + 1] - u[j])
    j = i
    while j < len(y) - 1 and y[j] > h:
        j += 1
    hi = u[j - 1] + (h - y[j - 1]) / (y[j] - y[j - 1]) * (u[j] - u[j - 1])
    return hi - lo, lo, hi


def lorentz_tail_fit(u, y, umin=4.5, umax=None):
    '''fit y = C / (u^2 + g^2) separately on each side for umin <= |u| <= umax; returns ((C_l, g_l), (C_r, g_r))'''
    from scipy.optimize import curve_fit
    umax = umax or np.abs(u).max()
    out = []
    for side in (-1, 1):
        m = (side * u >= umin) & (side * u <= umax)
        f = lambda uu, C, g: C / (uu ** 2 + g ** 2)
        p, _ = curve_fit(f, u[m], y[m], p0=(0.15, 1.0), bounds=([0.0, 0.0], [10.0, 10.0]))
        out.append(tuple(p))
    return out


def tail_flux(C, g, a):
    '''integral of C / (u^2 + g^2) from a to infinity'''
    return C / g * (np.pi / 2 - np.arctan(a / g)) if g > 0 else C / a


def analyse(grid, curves, basis):
    lines = []
    lines.append('Fig. 11 checks (method A, offsets removed); u in pix (1 pix = %.3f mas)' % PIX_MAS)
    lines.append('%-14s %8s %8s %9s %9s %8s %9s %8s %8s %9s %9s' % ('curve', 'peak', 'u_peak', 'FWHM_pix', 'FWHM_mas', 'int_plot',
                                                                     'tail_L+R', 'int_tot', 'mean_u', 'L(-2.5)', 'L(+2.5)'))
    stats = {}
    for key, y in curves.items():
        w, lo, hi = fwhm(grid, y)
        integ = np.trapz(y, grid)
        (Cl, gl), (Cr, gr) = lorentz_tail_fit(grid, y)
        tl, tr = tail_flux(Cl, gl, -grid[0]), tail_flux(Cr, gr, grid[-1])
        mean_u = np.trapz(grid * y, grid) / integ
        i = int(np.argmax(y))
        stats[key] = dict(peak=y[i], u_peak=grid[i], fwhm=w, integral=integ, tails=(tl, tr), C=(Cl, Cr), g=(gl, gr), mean_u=mean_u)
        lines.append('%-14s %8.4f %8.3f %9.3f %9.1f %8.4f %9.4f %8.4f %8.4f %9.4f %9.4f' % (
            key, y[i], grid[i], w, w * PIX_MAS, integ, tl + tr, integ + tl + tr, mean_u, np.interp(-2.5, grid, y), np.interp(2.5, grid, y)))
    lines.append('Lorentzian tail fits C/(u^2+g^2) on 4.5 <= |u| <= edge: ' + '; '.join(
        '%s: C=(%.3f, %.3f) g=(%.2f, %.2f)' % (k, *s['C'], *s['g']) for k, s in stats.items()))
    return lines, stats


def project_on_basis(grid_l, ys, grid_b, basis):
    '''least-squares projection of (L - H0) on H1..H3 over the common u range; returns coefficients and rms residual'''
    lo, hi = max(grid_l[0], grid_b[0]), min(grid_l[-1], grid_b[-1])
    m = (grid_l >= lo - 1e-9) & (grid_l <= hi + 1e-9)
    u = grid_l[m]
    H = np.array([np.interp(u, grid_b, basis[n]) for n in ('H0', 'H1', 'H2', 'H3')])
    out = {}
    for key, y in ys.items():
        r = y[m] - H[0]
        coef, *_ = np.linalg.lstsq(H[1:].T, r, rcond=None)
        resid = r - H[1:].T @ coef
        out[key] = (coef, float(np.sqrt(np.mean(r ** 2))), float(np.sqrt(np.mean(resid ** 2))), float(np.abs(resid).max()))
    return out


# --------------------------------------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('source')
    ap.add_argument('--work', required=True)
    ap.add_argument('--data', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data'))
    args = ap.parse_args()
    report = []
    panels = {name: digitize_panel(args.source, name, cfg) for name, cfg in PANELS.items()}

    # ---- axes report
    report.append('Axis calibration (least-squares linear maps; residuals of frame + gridline positions in image pixels)')
    for name, r in panels.items():
        cal = r['cal']
        report.append('  %-11s x: %d lines, rms %.2f px, %.3f px/pix | y: %d lines, rms %.2f px, %.2f px per unit; top frame -> %.4f '
                      '(label %s), bottom -> %.4f; legend mask %s' % (name, cal['n_x'], cal['rms_x'], cal['pix_per_u'], cal['n_y'],
                                                                      cal['rms_y'], cal['pix_per_y'], cal['y_top_fit'], PANELS[name]['y_top'],
                                                                      cal['y_bottom_fit'], r['legend']))
        img = load(os.path.join(args.source, PANELS[name]['file']))
        lc = label_check(img, cal)
        if lc:
            report.append('      y-label blob centres -> data value (expect the tick values): ' + ', '.join('%.4f' % v for v, _ in lc))

    # ---- Fig. 11
    keys = [(fov, k) for fov in (1, 2) for k in range(5)]
    curves_raw = {}
    lo_all, hi_all = -np.inf, np.inf
    for fov, k in keys:
        c = panels['fig11_fov%d' % fov]['curves']['nu%.2f' % NU[k]]
        for m in 'AB':
            lo_all, hi_all = max(lo_all, c[m]['u'].min()), min(hi_all, c[m]['u'].max())
    grid = np.round(np.arange(np.ceil(lo_all / DU) * DU, np.floor(hi_all / DU) * DU + DU / 2, DU), 4)
    out_cols = {}
    report.append('')
    report.append('Fig. 11 digitization (u range common to all curves and both methods: %.2f .. %.2f pix)' % (grid[0], grid[-1]))
    report.append('  stroke width perpendicular to the line (px, method A): ' + ', '.join(
        'FOV%d %.2f: %.2f' % (fov, NU[k], panels['fig11_fov%d' % fov]['curves']['nu%.2f' % NU[k]]['A']['w_perp']) for fov, k in keys))
    report.append('  check of the one-sided rule (clean edge +- half the slope-corrected stroke width) on two-sided runs, in image px '
                  '(median / rms / N; method A):')
    for fov, k in keys:
        t = panels['fig11_fov%d' % fov]['curves']['nu%.2f' % NU[k]]['A']['onesided_test']
        report.append('    FOV%d %.2f: %+.3f / %.3f / %d' % (fov, NU[k], np.median(t), np.sqrt(np.mean(t ** 2)), len(t)))
    wing = {}
    for fov, k in keys:
        c = panels['fig11_fov%d' % fov]['curves']['nu%.2f' % NU[k]]
        ya, ia, _, _ = resample(c['A']['u'], c['A']['y'], grid)
        yb, ib, _, _ = resample(c['B']['u'], c['B']['y'], grid)
        name = 'fov%d_nu%.2f' % (fov, NU[k])
        curves_raw[name] = (ya, yb, ia | ib)
        wl = ya[(grid >= grid[0]) & (grid <= grid[0] + 1.0)].mean()
        wr = ya[(grid >= grid[-1] - 1.0) & (grid <= grid[-1])].mean()
        wing[(fov, k)] = (wl, wr)
    report.append('  offsets: far-wing levels (mean over the outer 1 pix of each side, before offset removal) and differences between '
                  'consecutive colours (the caption says 0.02):')
    for fov in (1, 2):
        lv = [wing[(fov, k)] for k in range(5)]
        report.append('    FOV%d left : ' % fov + ' '.join('%.4f' % v[0] for v in lv) + ' | diffs ' + ' '.join(
            '%.4f' % (lv[k + 1][0] - lv[k][0]) for k in range(4)))
        report.append('    FOV%d right: ' % fov + ' '.join('%.4f' % v[1] for v in lv) + ' | diffs ' + ' '.join(
            '%.4f' % (lv[k + 1][1] - lv[k][1]) for k in range(4)))
    # pixel -> data scale for the line-centre error
    sc = panels['fig11_fov1']['cal']['pix_per_y']
    report.append('  line-centre error: 0.25 image px = %.5f pix^-1 in y (%.2f px per 0.01), = %.4f pix in u' % (
        0.25 / sc, 0.01 * sc, 0.25 / panels['fig11_fov1']['cal']['pix_per_u']))
    report.append('  method B - method A (pix^-1): rms / max |diff| / interpolated u-ranges')
    final = {}
    for fov, k in keys:
        name = 'fov%d_nu%.2f' % (fov, NU[k])
        ya, yb, interp = curves_raw[name]
        off = 0.02 * k
        final[name] = ya - off
        d = yb - ya
        ranges = _ranges(grid, interp)
        out_cols[name] = (ya - off, d, interp)
        slope = np.gradient(ya, grid)
        steep = np.abs(slope) > 0.05
        du = d[steep] / np.abs(slope[steep])
        c = panels['fig11_fov%d' % fov]['curves']['nu%.2f' % NU[k]]['A']
        one = np.mean(c['n_sides'] == 1)
        report.append('    %-14s rms %.5f max %.5f | steep parts (|dL/du| > 0.05) as a u-shift: rms %.4f max %.4f pix | one-sided '
                      'points %.0f%% | interpolated: %s' % (name, np.sqrt(np.mean(d ** 2)), np.abs(d).max(), np.sqrt(np.mean(du ** 2)),
                                                           np.abs(du).max(), 100 * one, ranges or 'none'))

    # ---- Fig. 2
    blo, bhi = -np.inf, np.inf
    for n in ('H0', 'H1', 'H2', 'H3'):
        c = panels[n]['curves'][n]
        for m in 'AB':
            blo, bhi = max(blo, c[m]['u'].min()), min(bhi, c[m]['u'].max())
    bgrid = np.round(np.arange(np.ceil(blo / DU) * DU, np.floor(bhi / DU) * DU + DU / 2, DU), 4)
    basis, bcols = {}, {}
    report.append('')
    report.append('Fig. 2 digitization (u range %.2f .. %.2f pix)' % (bgrid[0], bgrid[-1]))
    for n in ('H0', 'H1', 'H2', 'H3'):
        c = panels[n]['curves'][n]
        ya, ia, _, _ = resample(c['A']['u'], c['A']['y'], bgrid)
        yb, ib, _, _ = resample(c['B']['u'], c['B']['y'], bgrid)
        basis[n] = ya
        d = yb - ya
        bcols[n] = (ya, d, ia | ib)
        sc = panels[n]['cal']['pix_per_y']
        even = 0.5 * (ya + ya[::-1])
        odd = 0.5 * (ya - ya[::-1])
        report.append('  %s: stroke width %.2f px; B-A rms %.2e max %.2e; 0.25 px = %.2e; integral %.5f (abs integral %.4f); '
                      'rms even part %.2e, rms odd part %.2e; interpolated: %s' % (
                          n, c['A']['w_perp'], np.sqrt(np.mean(d ** 2)), np.abs(d).max(), 0.25 / sc, np.trapz(ya, bgrid),
                          np.trapz(np.abs(ya), bgrid), np.sqrt(np.mean(even ** 2)), np.sqrt(np.mean(odd ** 2)), _ranges(bgrid, ia | ib) or 'none'))
    report.append('  (the grid is symmetric about u = 0 only if its ends are; even/odd parts use the reflected grid: ends %.2f, %.2f)' % (
        bgrid[0], bgrid[-1]))

    # ---- analysis
    report.append('')
    lines, stats = analyse(grid, final, basis)
    report += lines
    proj = project_on_basis(grid, final, bgrid, basis)
    report.append('')
    report.append('Projection of (L_fig11 - H0) on H1..H3 (least squares over the common u range):')
    for key, (coef, r0, r1, rmax) in proj.items():
        report.append('  %-14s h1..h3 = %+.3f %+.3f %+.3f; rms(L - H0) = %.4f -> residual rms %.4f, max %.4f' % (key, *coef, r0, r1, rmax))

    # ---- write data
    os.makedirs(args.data, exist_ok=True)
    write_csv(os.path.join(args.data, 'gaia_edr3_lsf_digitized.csv'), grid, out_cols, report_fig11_header(panels, out_cols, grid))
    write_csv(os.path.join(args.data, 'gaia_edr3_lsf_basis_digitized.csv'), bgrid, bcols, report_basis_header(panels, bcols, bgrid))
    os.makedirs(args.work, exist_ok=True)
    with open(os.path.join(args.work, 'digitization_checks.txt'), 'w') as f:
        f.write('\n'.join(report) + '\n')
    print('\n'.join(report))
    check_figure(args.source, panels, grid, out_cols, bgrid, bcols, os.path.join(args.work, 'gaia_lsf_digitization_check.png'))


def _ranges(grid, flag):
    out = []
    for s, e in _runs_of(flag):
        out.append('%.2f..%.2f' % (grid[s], grid[e - 1]))
    return ', '.join(out)


SOURCE_NOTE = ('# Source: Rowell, N., Davidson, M., Lindegren, L., et al. 2021, A&A 649, A11 (arXiv:2012.02069), "Gaia Early Data Release 3: '
               'Modelling and calibration of Gaia\'s point and line spread functions".\n')


def report_fig11_header(panels, cols, grid):
    h = [SOURCE_NOTE,
         '# Figure 11: calibrated AL LSF of the AF2-9 CCDs, window class WC1 (1D windows), mean over the calibrations shown in the figure '
         '(EDR3), for five effective wavenumbers nu_eff (1/micron); FOV1 = left panel, FOV2 = right panel.\n',
         '# Digitized from the raster image fig11-000.png (1280x480 px, extracted with pdfimages from the arXiv PDF) by '
         'sample_fit/digitize_gaia_lsf.py (method in its docstring).\n',
         '# u_pix: along-scan offset in pixels (1 pix = 58.933 mas), sample position minus source position as in Rowell et al. Eq. 1. '
         'L: LSF in pix^-1 (flux fraction per pixel; includes the pixel integration).\n',
         '# Vertical offsets REMOVED: the curve for nu_eff index k (k=0..4 for 1.24, 1.36, 1.48, 1.60, 1.72) was shifted down by 0.02*k '
         '(figure caption; the far-wing levels agree, see digitization_checks.txt in the work folder).\n',
         '# Columns per curve: L_<fov>_<nu> (method A: coverage-weighted line centre), dB_<fov>_<nu> (method B - method A: independent '
         'threshold-edge digitization; a digitization-error estimate), interp_<fov>_<nu> (1 = no measured point within this u-gap, '
         'linearly interpolated).\n']
    for name, (y, d, interp) in cols.items():
        h.append('# %s: B-A rms %.5f, max %.5f pix^-1; interpolated u-ranges: %s\n' % (name, np.sqrt(np.mean(d ** 2)), np.abs(d).max(),
                                                                                    _ranges(grid, interp) or 'none'))
    cal = panels['fig11_fov1']['cal']
    h.append('# Where curves overlap, the centre is the clean stroke edge +- half the measured stroke width (2.0-2.1 image px); tested on '
             'two-sided runs this rule has an rms error of 0.15-0.20 image px per point (digitization_checks.txt).\n')
    h.append('# Image scale: %.2f px per pix in u, %.1f px per unit of L; a 0.25-px line-centre error = %.4f pix in u or %.5f pix^-1 in L.\n'
             % (cal['pix_per_u'], cal['pix_per_y'], 0.25 / cal['pix_per_u'], 0.25 / cal['pix_per_y']))
    h.append('# Caveats: one window class (AF2-9 WC1), averaged over CCDs and time as in the figure, EDR3 calibration (not DR4); '
             'AC position, CCD, time, AC rate and gate dependences are not included; wings beyond the plotted range are not part of this table.\n')
    return h


def report_basis_header(panels, cols, grid):
    h = [SOURCE_NOTE,
         '# Figure 2: mean LSF H0 and the first three basis components H1, H2, H3 of the 1D LSF model L(u) = H0(u) + sum_n h_n H_n(u) '
         '(simulation-based, used for both telescopes).\n',
         '# Digitized from the raster images fig2-000.png .. fig2-003.png (640x480 px each, from the arXiv PDF) by '
         'sample_fit/digitize_gaia_lsf.py. u_pix in pixels (58.933 mas); values in pix^-1.\n',
         '# Columns: <H> (method A), dB_<H> (method B - method A), interp_<H> (1 = linearly interpolated across a gap).\n']
    for name, (y, d, interp) in cols.items():
        sc = panels[name]['cal']['pix_per_y']
        h.append('# %s: B-A rms %.2e, max %.2e pix^-1; 0.25 image px = %.2e pix^-1; interpolated u-ranges: %s\n' % (
            name, np.sqrt(np.mean(d ** 2)), np.abs(d).max(), 0.25 / sc, _ranges(grid, interp) or 'none'))
    return h


def write_csv(path, grid, cols, header):
    names = ['u_pix']
    data = [grid]
    for name, (y, d, interp) in cols.items():
        names += ['L_' + name if name.startswith('fov') else name, 'dB_' + name, 'interp_' + name]
        data += [y, d, interp.astype(int)]
    with open(path, 'w') as f:
        f.writelines(header)
        f.write(','.join(names) + '\n')
        for row in zip(*data):
            f.write(','.join(['%.2f' % row[0]] + ['%d' % v if isinstance(v, (np.integer, int)) else '%.6f' % v for v in row[1:]]) + '\n')


def check_figure(src, panels, grid, cols, bgrid, bcols, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family': 'serif', 'mathtext.fontset': 'cm', 'xtick.direction': 'in', 'ytick.direction': 'in',
                         'xtick.top': True, 'ytick.right': True, 'font.size': 9})
    fig = plt.figure(figsize=(12, 11))
    gs = fig.add_gridspec(4, 4, height_ratios=[2.2, 1.0, 1.6, 1.0], hspace=0.42, wspace=0.45)
    line_cols = ['#ff0000', '#ff7f00', '#e0b400', '#0000ff', '#800080']
    for fov in (1, 2):
        cfg = PANELS['fig11_fov%d' % fov]
        cal = panels['fig11_fov%d' % fov]['cal']
        img = load(os.path.join(src, cfg['file'])) / 255.0
        ax = fig.add_subplot(gs[0, 2 * (fov - 1):2 * fov])
        x0, x1 = cal['to_u'](cfg['cols'][0] - 0.5), cal['to_u'](cfg['cols'][1] - 0.5)
        y0, y1 = cal['to_y'](img.shape[0] - 0.5), cal['to_y'](-0.5)
        ax.imshow(img[:, cfg['cols'][0]:cfg['cols'][1]], extent=(x0, x1, y0, y1), aspect='auto', alpha=0.45, interpolation='nearest')
        for k in range(5):
            y, d, interp = cols['fov%d_nu%.2f' % (fov, NU[k])]
            ax.plot(grid, y + 0.02 * k, color='k', lw=0.6)
            yi = np.where(interp, y + 0.02 * k, np.nan)
            ax.plot(grid, yi, color='c', lw=1.5)
        ax.set_xlim(-10, 10)
        ax.set_ylim(-0.01, 0.56)
        ax.set_xlabel(r'$u$ [pix]')
        ax.set_ylabel(r'$L + 0.02k$ [pix$^{-1}$]')
        ax.set_title('Fig. 11, FOV%d: digitized (black) on the original (faded)' % fov, fontsize=9)
        ax2 = fig.add_subplot(gs[1, 2 * (fov - 1):2 * fov])
        for k in range(5):
            y, d, interp = cols['fov%d_nu%.2f' % (fov, NU[k])]
            ax2.plot(grid, 1e3 * d, color=line_cols[k], lw=0.8, label=r'$\nu_{\rm eff}=%.2f$' % NU[k])
        sc = cal['pix_per_y']
        ax2.axhspan(-1e3 * 0.25 / sc, 1e3 * 0.25 / sc, color='0.85', zorder=0, label=r'$\pm 0.25$ image px')
        ax2.set_xlim(-10, 10)
        ax2.set_xlabel(r'$u$ [pix]')
        ax2.set_ylabel(r'$L_B - L_A$ [$10^{-3}$ pix$^{-1}$]')
        lo, hi = ax2.get_ylim()
        ax2.set_ylim(lo - 0.6 * (hi - lo), hi)
        if fov == 1:
            ax2.legend(fontsize=7, ncol=3, loc='lower left', frameon=False, handlelength=1.2, columnspacing=0.8)
    for i, n in enumerate(('H0', 'H1', 'H2', 'H3')):
        cfg = PANELS[n]
        cal = panels[n]['cal']
        img = load(os.path.join(src, cfg['file'])) / 255.0
        ax = fig.add_subplot(gs[2, i])
        x0, x1 = cal['to_u'](-0.5), cal['to_u'](img.shape[1] - 0.5)
        y0, y1 = cal['to_y'](img.shape[0] - 0.5), cal['to_y'](-0.5)
        ax.imshow(img, extent=(x0, x1, y0, y1), aspect='auto', alpha=0.45, interpolation='nearest')
        y, d, interp = bcols[n]
        ax.plot(bgrid, y, color='k', lw=0.6)
        ax.set_xlim(-10, 10)
        ax.set_ylim(cal['y_bottom_fit'], cal['y_top_fit'])
        ax.set_xlabel(r'$u$ [pix]')
        ax.set_title(r'Fig. 2: $H_%s$' % n[1], fontsize=9)
        if i == 0:
            ax.set_ylabel(r'$H_n$ [pix$^{-1}$]')
        ax2 = fig.add_subplot(gs[3, i])
        ax2.plot(bgrid, 1e3 * d, color='g', lw=0.8)
        sc = cal['pix_per_y']
        ax2.axhspan(-1e3 * 0.25 / sc, 1e3 * 0.25 / sc, color='0.85', zorder=0)
        ax2.set_xlim(-10, 10)
        ax2.set_xlabel(r'$u$ [pix]')
        if i == 0:
            ax2.set_ylabel(r'$H_B - H_A$ [$10^{-3}$ pix$^{-1}$]')
    fig.savefig(path, dpi=150, bbox_inches='tight')
    print('wrote', path)


if __name__ == '__main__':
    main()
