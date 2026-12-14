"""Centroid pull curve with Gaia's digitized EDR3 LSF as both the truth and the IPD model.  SIMULATION (noise-free windows).
The pull = the position of a one-star fit (free position and flux, background known = 0, weights of the noise-free counts) to a 1D window
of 12 or 18 samples centred on the brighter star, which also holds a fainter star of flux ratio f at along-scan offset s; averaged over 8
sub-sample phases. This is the recipe of gaiamock_tertiary's pull table (tertiary_validation/bias_calibration.py, make_bias_table.py),
with Gaia's per-sample LSF L(u) (gaiamock_samples.gaia_lsf_density; already integrated over the sample) of FOV1 or FOV2 at nu_eff = 1.43
for both stars, instead of the diffraction LSF. Compared with gaiamock_tertiary.centroid_bias ('lsf_diffraction', the main code's
table, identical to gaiamock_polish/data/tertiary_centroid_bias.npz) and with gaiamock.al_bias_binary (Lindegren et al. 2022, u = 90 mas).
The diffraction pull is also recomputed with this script's fitter (module reference LSF) as a check of the method.
SMOOTH_MAS: the digitized L(u) has small-scale digitization noise (rms 0.0002-0.0009 pix^-1, README), which makes the raw pull curves
jagged (up to ~1.4 mas at f = 0.5); the main curves use L smoothed by a Gaussian of SMOOTH_MAS = 3 mas (0.05 pix; it widens the LSF by
~0.2 %), and the raw curves are kept as raw_gaia_* for comparison.
    python sample_fit/gaia_lsf_pull.py run OUT.npz          (about 2 min)
    python sample_fit/gaia_lsf_pull.py summary OUT.npz [OUT.txt]
    python sample_fit/gaia_lsf_pull.py figure OUT.npz OUT_PREFIX
    python sample_fit/gaia_lsf_pull.py systems OUT.jsonl [N]   effect on the centroid route (in-memory table swap; see systems())
"""
import os, sys, json, time
import numpy as np
from scipy.optimize import least_squares
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
from gaiamock3plus import gaiamock as gm
from gaiamock3plus import gaiamock_tertiary as gt
from gaiamock3plus import gaiamock_samples as gs

NU = 1.43
FS = (0.1, 0.3, 0.5)
WINDOWS = (12, 18)
_s = np.unique(np.concatenate([np.arange(0, 400.1, 4.0), np.arange(400, 1000.1, 10.0), np.arange(1000, 1500.1, 25.0)]))
S = np.concatenate([-_s[::-1][:-1], _s])
PHASES = np.linspace(-gs.PIX / 2, gs.PIX / 2, 8, endpoint=False)
SMOOTH_MAS = 3.0


def per_sample(kind, fov=None, smooth_mas=0.0):
    """per-sample flux function prof(centres, pos) of a unit source; smooth_mas: Gaussian smoothing of Gaia's L(u)"""
    if kind == 'gaia':
        from scipy.ndimage import gaussian_filter1d
        dens = gs.gaia_lsf_density(NU, fov)
        if smooth_mas > 0:
            dens = gaussian_filter1d(dens, smooth_mas / (gs._GRID01[1] - gs._GRID01[0]))
        return lambda c, u: np.interp(c - u, gs._GRID01, dens, left=0.0, right=0.0)
    return lambda c, u: gs.pixel_profile(c, u)


def shift(prof, s, f, n, phase):
    centres = (np.arange(n) - (n - 1) / 2) * gs.PIX + phase
    d = prof(centres, 0.0) + f * prof(centres, s)
    w = 1 / np.sqrt(np.maximum(d, 1e-6))
    r = least_squares(lambda p: w * (p[1] * prof(centres, p[0]) - d), x0=[f / (1 + f) * s if abs(s) < 60 else 0.0, 1 + f], method='lm')
    return r.x[0]


def curve(prof, f, n):
    return np.array([0.0 if s == 0 else np.mean([shift(prof, s, f, n, ph) for ph in PHASES]) for s in S])


def run(path):
    out = dict(S=S, FS=np.array(FS), nu=NU, smooth_mas=SMOOTH_MAS)
    t0 = time.time()
    for n in WINDOWS:
        for f in FS:
            for fov in (1, 2):
                out['gaia_fov%d_%d_%.1f' % (fov, n, f)] = curve(per_sample('gaia', fov, SMOOTH_MAS), f, n)
                out['raw_gaia_fov%d_%d_%.1f' % (fov, n, f)] = curve(per_sample('gaia', fov), f, n)
            out['diffcheck_%d_%.1f' % (n, f)] = curve(per_sample('ref'), f, n)
            out['table_%d_%.1f' % (n, f)] = gt.centroid_bias(S, f, 'lsf_diffraction', window=n)
            out['lindegren_%.1f' % f] = gt.centroid_bias(S, f, 'lindegren')
            print('window %d f %.1f done (%.0f s)' % (n, f, time.time() - t0), flush=True)
    np.savez(path, **out)


def _at(S_, y, mask):
    i = np.argmax(np.abs(y) * mask)
    return abs(y[i]), S_[i]


def summary(path, txt=None):
    z = np.load(path)
    S_ = z['S']
    lines = ['Pull curves (mas): one-star fit to a noise-free window, phase-averaged; Gaia EDR3 LSF nu_eff %.2f (smoothed by %.0f mas) as truth and IPD model. SIMULATION.' % (z['nu'], z['smooth_mas']),
             'diff = Gaia - main-code table (diffraction LSF); max |.| over |s| <= 1500 mas, at s; rms over |s| <= 600 mas.',
             'asym = pull(s) + pull(-s) (zero for a symmetric LSF); FOV1 - FOV2 = difference between the fields of view.']
    for n in WINDOWS:
        for f in z['FS']:
            tab, lin = z['table_%d_%.1f' % (n, f)], z['lindegren_%.1f' % f]
            chk = z['diffcheck_%d_%.1f' % (n, f)]
            pk = _at(S_, tab, 1)
            lines.append('window %d, f = %.1f: table peak |pull| %.2f mas at %+.0f; method check (recomputed diffraction - table): max %.3f mas'
                         % (n, f, pk[0], pk[1], np.abs(chk - tab).max()))
            g = {fov: z['gaia_fov%d_%d_%.1f' % (fov, n, f)] for fov in (1, 2)}
            for fov in (1, 2):
                dif = g[fov] - tab
                m, s_at = _at(S_, dif, 1)
                rms = np.sqrt(np.mean(dif[np.abs(S_) <= 600] ** 2))
                mg, sg = _at(S_, g[fov], 1)
                asym = g[fov] + g[fov][::-1]                 # S is symmetric: S[::-1] = -S
                ma, sa = _at(S_, asym, S_ > 0)
                dl, sl = _at(S_, g[fov] - lin, 1)
                lines.append('   FOV%d: peak |pull| %.2f mas at %+.0f; Gaia - table max %.2f mas at %+.0f, rms %.2f; Gaia - Lindegren max %.2f at %+.0f; '
                             'asym max %.2f mas at s = %.0f' % (fov, mg, sg, m, s_at, rms, dl, sl, ma, sa))
            raw = max(np.abs(z['raw_gaia_fov%d_%d_%.1f' % (fov, n, f)] - g[fov]).max() for fov in (1, 2))
            lines.append('   raw (unsmoothed) L - smoothed: max %.2f mas (digitization noise)' % raw)
            mean = 0.5 * (g[1] + g[2])
            m, s_at = _at(S_, mean - tab, 1)
            mf, sf = _at(S_, g[1] - g[2], 1)
            lines.append('   FOV mean - table max %.2f mas at %+.0f; FOV1 - FOV2 max %.2f mas at %+.0f; |pull| > 0.1 mas beyond %.0f mas (Gaia FOV1), %.0f (FOV2), %.0f (table)'
                         % (m, s_at, mf, sf, *[np.abs(S_[np.abs(c) > 0.1]).max() for c in (g[1], g[2], tab)]))
    text = '\n'.join(lines)
    print(text)
    if txt:
        open(txt, 'w').write(text + '\n')


def figure(path, prefix):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family': 'serif', 'mathtext.fontset': 'cm', 'font.size': 13, 'axes.labelsize': 14, 'xtick.direction': 'in',
                         'ytick.direction': 'in', 'xtick.top': True, 'ytick.right': True, 'legend.frameon': False})
    z = np.load(path)
    S_ = z['S']
    cols = dict(zip(FS, plt.cm.viridis([0.05, 0.45, 0.8])))
    fig, axes = plt.subplots(3, 2, figsize=(12, 10.5), sharex=True, layout='constrained', gridspec_kw=dict(height_ratios=[1.6, 1, 1]))
    for j, n in enumerate(WINDOWS):
        a0, a1, a2 = axes[:, j]
        for f in FS:
            c = cols[f]
            tab = z['table_%d_%.1f' % (n, f)]
            g1, g2 = z['gaia_fov1_%d_%.1f' % (n, f)], z['gaia_fov2_%d_%.1f' % (n, f)]
            a0.plot(S_, tab, color=c, lw=2.2, alpha=0.45)
            a0.plot(S_, g1, color=c, lw=1.2)
            a0.plot(S_, g2, color=c, lw=1.2, ls='--')
            a0.plot(S_, z['lindegren_%.1f' % f], color=c, lw=1.0, ls=':')
            a1.plot(S_, g1 - tab, color=c, lw=1.2, label=r'$f=%.1f$' % f)
            a1.plot(S_, g2 - tab, color=c, lw=1.2, ls='--')
            pos = S_ > 0
            a2.plot(S_[pos], (g1 + g1[::-1])[pos], color=c, lw=1.2)
            a2.plot(S_[pos], (g2 + g2[::-1])[pos], color=c, lw=1.2, ls='--')
        for a in (a0, a1, a2):
            a.axhline(0, color='0.6', lw=0.7)
        a0.set_title('%d-sample window' % n, fontsize=14)
        a2.set_xlabel(r'along-scan offset of the neighbor $s$ (mas)')
        a2.set_xlim(-1500, 1500)
    axes[0, 0].set_ylabel('centroid pull (mas)')
    axes[1, 0].set_ylabel('Gaia $-$ table (mas)')
    axes[2, 0].set_ylabel(r'pull$(s)$ + pull$(-s)$ (mas)')
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color='0.3', lw=2.2, alpha=0.45), Line2D([], [], color='0.3', lw=1.2), Line2D([], [], color='0.3', lw=1.2, ls='--'),
         Line2D([], [], color='0.3', lw=1.0, ls=':')]
    axes[0, 0].legend(h, ['table (diffraction LSF)', 'Gaia LSF, FOV1', 'Gaia LSF, FOV2', 'Lindegren'], loc='lower right', fontsize=10.5)
    axes[1, 1].legend(loc='upper left', fontsize=10.5)
    axes[2, 1].text(0.98, 0.92, r'$s > 0$ only', transform=axes[2, 1].transAxes, ha='right', va='top', fontsize=11)
    for ext in ('png', 'pdf'):
        fig.savefig('%s.%s' % (prefix, ext), dpi=150)


def systems(path, n=6):
    """Centroid route with Gaia's LSF as the truth AND as the IPD model (one-star fits per window with Gaia's LSF of the transit's FOV),
    fitted by gaiamock_tertiary.fit_tertiary_cascade (neighbor prior as search_batch.py) twice: with the main code's pull table, and with
    its 18-sample diffraction table REPLACED IN MEMORY by the Gaia pull table (the mean of FOV1 and FOV2 at nu_eff 1.43, all f of the
    table grid; the table has no FOV dimension). Nothing is written to the table file. Systems: G = 15 binary of one_system.make_system,
    neighbor f = 0.3 at 100 and 200 mas, binary nu_eff 1.48, neighbor 1.36. SIMULATION."""
    import one_system as os1
    cf = gm.read_in_C_functions()
    T = gt._bias_table()
    orig = T['diffraction_18'].copy()
    F_tab, S_tab = T['flux_ratio'], T['s_mas']
    # Gaia pull table on the table's own grid (|s| <= 1500 mas, zero beyond as the Gaia LSF's contribution there is not computed)
    cache = path + '.gaia_table.npy'
    if os.path.exists(cache):
        gtab = np.load(cache)
    else:
        sel = np.abs(S_tab) <= 1500
        gtab = np.zeros_like(orig)
        for j, f in enumerate(F_tab):
            for fov in (1, 2):
                prof = per_sample('gaia', fov)
                gtab[sel, j] += 0.5 * np.array([0.0 if s == 0 else np.mean([shift(prof, s, f, 18, ph) for ph in PHASES]) for s in S_tab[sel]])
            print('gaia table column %d/%d' % (j + 1, len(F_tab)), flush=True)
        np.save(cache, gtab)
    done = {(r['seed'], r['table']) for r in map(json.loads, open(path))} if os.path.exists(path) else set()
    for rho in (100.0, 200.0):
        for k in range(n):
            seed = 87000 + int(rho) + k
            if all((seed, tb) in done for tb in ('diffraction', 'gaia_mean')):
                continue
            d, nb, prior, truth = os1.make_system(rho, 0.3, seed, cf, colours=(1.48, 1.36), lsf_truth=dict(gaia_edr3=True))
            d['lsf_model'] = gs.lsf_model('gaia_edr3')                    # the IPD's one-star fits use Gaia's LSF of each FOV
            t, psi, pf, obs, err = gs.window_centroids(d)
            for tb in ('diffraction', 'gaia_mean'):
                if (seed, tb) in done:
                    continue
                T['diffraction_18'] = orig if tb == 'diffraction' else gtab.astype(orig.dtype)
                t0 = time.time()
                fit, key, _ = gt.fit_tertiary_cascade(t, psi, pf, obs, err, cf, prior, window=18, binned=False)
                T['diffraction_18'] = orig
                row = dict(seed=seed, rho=rho, f_true=0.3, table=tb, model=key, P=float(fit['theta'][5]), a0=float(fit['a0_mas']), sa0=float(fit['sigma_a0_mas']),
                           f=float(fit['tertiary']['values']['flux_ratio']), seconds=time.time() - t0)
                with open(path, 'a') as fh:
                    fh.write(json.dumps(row) + '\n')
                print('rho %.0f seed %d %-11s P %7.1f a0 %.3f+-%.3f (z %+.2f) f %.3f %.0fs' % (rho, seed, tb, row['P'], row['a0'], row['sa0'],
                      (row['a0'] - 1.5) / row['sa0'], row['f'], row['seconds']), flush=True)
    rows = [json.loads(line) for line in open(path)]
    for tb in ('diffraction', 'gaia_mean'):
        q = [r for r in rows if r['table'] == tb]
        ok = [r for r in q if abs(r['P'] / 400 - 1) < 0.05]
        zz = np.array([(r['a0'] - 1.5) / r['sa0'] for r in ok])
        print('%-11s n %d: P right %d, a0 z mean %+.2f rms %.2f, |z|>3 %d, flux error median %.1f %%' % (tb, len(q), len(ok), zz.mean(), np.sqrt(np.mean(zz ** 2)),
              np.sum(np.abs(zz) > 3), 100 * np.median([abs(r['f'] / 0.3 - 1) for r in q])))


if __name__ == '__main__':
    mode = sys.argv[1]
    if mode == 'run':
        run(sys.argv[2])
    elif mode == 'summary':
        summary(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None)
    elif mode == 'figure':
        figure(sys.argv[2], sys.argv[3])
    elif mode == 'systems':
        systems(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 6)
