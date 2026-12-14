"""Orbit-detection threshold test of the sample fit's period search (search_samples).  SIMULATION ONLY.
G = 15 binary (parallax 5 mas, P = 400 d, e = 0.3 if there is an orbit), one neighbor with flux ratio 0.3 at 50/100/200/400 mas, the neighbor prior of
search_batch.py (dra, ddec +-5 mas with random offsets; flux ratio +-20 %).
  null   a0 = 0 (no orbit at all: make_system gives exactly zero photocenter motion), 15 seeds per separation
  weak   a0 = 0.1, 0.2, 0.4 mas, 8 seeds per separation per a0
Seeds start at 50000 (the batch.py / search_batch.py seeds are below 5000).
    python sample_fit/null_test.py run OUT.jsonl [--sets null,weak] [--n-null 15] [--n-weak 8]     (resumable)
    python sample_fit/null_test.py summary OUT.jsonl [--null-per-sep N]
"""
import os, sys, json, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
RHO = (50.0, 100.0, 200.0, 400.0)
FLUX = 0.3
WEAK_A0 = (0.1, 0.2, 0.4)
P_TRUE = 400.0
SEED0 = 50000
THRESHOLDS = (0.0, 10.0, 25.0)


def systems(sets=('null', 'weak'), n_null=15, n_weak=8):
    """list of dicts(set, a0, rho, seed); seeds are unique per (set, a0, rho, k)"""
    out = []
    if 'null' in sets:
        for i, rho in enumerate(RHO):
            for k in range(n_null):
                out.append(dict(set='null', a0=0.0, rho=rho, seed=SEED0 + 100 * i + k))
    if 'weak' in sets:
        for m, a0 in enumerate(WEAK_A0):
            for i, rho in enumerate(RHO):
                for k in range(n_weak):
                    out.append(dict(set='weak', a0=a0, rho=rho, seed=SEED0 + 1000 * (m + 1) + 100 * i + k))
    return out


def dr3_like_cuts(P, a0, sa0, sig_ecc, plx, splx):
    """the DR3-like cuts of gaiamock that can be evaluated on a sample fit; F2 (the goodness of fit of the centroid-fit residuals) does not exist for samples"""
    a_ok = bool(a0 / sa0 > max(5.0, 158 / np.sqrt(P)))
    plx_ok = bool(plx / splx > 20000 / P)
    ecc_ok = bool(sig_ecc < 0.079 * np.log(P) - 0.244)
    return dict(cut_a0=a_ok, cut_plx=plx_ok, cut_ecc=ecc_ok, cuts_all=a_ok and plx_ok and ecc_ok)


def run(path, sets, n_null, n_weak):
    import one_system as os1
    gm, gs = os1.gm, os1.gs
    cf = gm.read_in_C_functions()
    done = {r['seed'] for r in map(json.loads, open(path))} if os.path.exists(path) else set()
    for s in systems(sets, n_null, n_weak):
        if s['seed'] in done:
            continue
        t0 = time.time()
        d, nb, prior, truth = os1.make_system(s['rho'], FLUX, s['seed'], cf, a0=s['a0'])
        sp = {'dra': prior['dra'], 'ddec': prior['ddec'], 'log10_f': (np.log10(prior['flux_ratio'][0]), 0.2 / np.log(10))}
        best, info = gs.search_samples(d, cf, prior=sp)
        flat = info['no_orbit']
        p, err = best['p'], best['errors']
        P, ecc = float(p[5]), float(p[7])
        row = dict(s, P=P, ecc=ecc, a0_fit=best['a0_mas'], sa0=best['sigma_a0_mas'], a0_over_sa0=best['a0_mas'] / best['sigma_a0_mas'],
                   sig_ecc=float(err[7]), plx=float(p[2]), splx=float(err[2]), f=best['flux_ratio'], sf=best['sigma_flux_ratio'],
                   chi2_red=best['chi2'] / best['n'], chi2_red_noorbit=flat['chi2'] / flat['n'], chi2_total=best['chi2'] + best['chi2_prior'],
                   chi2_total_noorbit=flat['chi2'] + flat['chi2_prior'], delta_chi2=info['delta_chi2'], delta_bic=info['delta_bic'],
                   n=best['n'], n_candidates=len(info['candidates']), fit_success=best['success'], P_true=P_TRUE if s['a0'] > 0 else None,
                   P_ok=bool(abs(P / P_TRUE - 1) < 0.05) if s['a0'] > 0 else None, seconds=time.time() - t0)
        row.update(dr3_like_cuts(P, row['a0_fit'], row['sa0'], row['sig_ecc'], row['plx'], row['splx']))
        with open(path, 'a') as fh:
            fh.write(json.dumps(row) + '\n')
        print('%-4s a0 %.1f rho %3.0f seed %5d: P %8.1f e %.2f a0 %.3f+-%.3f (%.1f sig) dchi2 %7.1f dbic %7.1f chi2r %.4f/%.4f cuts %s %.0fs'
              % (s['set'], s['a0'], s['rho'], s['seed'], P, ecc, row['a0_fit'], row['sa0'], row['a0_over_sa0'], row['delta_chi2'], row['delta_bic'],
                 row['chi2_red'], row['chi2_red_noorbit'], row['cuts_all'], row['seconds']), flush=True)


def wilson(k, n, z=1.0):
    """Wilson score interval (default 1 sigma, 68 %) for k of n"""
    if n == 0:
        return np.nan, np.nan
    ph = k / n
    den = 1 + z ** 2 / n
    c = (ph + z ** 2 / (2 * n)) / den
    h = z * np.sqrt(ph * (1 - ph) / n + z ** 2 / (4 * n ** 2)) / den
    return max(0.0, c - h), min(1.0, c + h)


def frac(k, n):
    """k/n with the Wilson 68 % interval; for k = 0 (k = n) also the one-sided 95 % upper (lower) limit, 1 - 0.05^(1/n) (0.05^(1/n))"""
    lo, hi = wilson(k, n)
    text = '%2d/%-3d = %5.1f%% [%4.1f, %5.1f]' % (k, n, 100 * k / n, 100 * lo, 100 * hi)
    if k == 0:
        text += ' (95%% upper limit %.1f%%)' % (100 * (1 - 0.05 ** (1 / n)))
    elif k == n:
        text += ' (95%% lower limit %.1f%%)' % (100 * 0.05 ** (1 / n))
    return text


def summary(path, null_per_sep=None):
    """null_per_sep: use only the first N null seeds per separation (the seeds are SEED0 + 100 i + k)"""
    rows = [json.loads(line) for line in open(path)]
    if null_per_sep:
        rows = [r for r in rows if r['set'] != 'null' or r['seed'] % 100 < null_per_sep]
    null = [r for r in rows if r['set'] == 'null']
    print('rows: %d (null %d, weak %d); median time %.1f s' % (len(rows), len(null), len(rows) - len(null), np.median([r['seconds'] for r in rows])))
    if null:
        for key in ('delta_chi2', 'delta_bic'):
            v = np.array([r[key] for r in null])
            print('NULL %-10s n=%d: median %.1f, 95th %.1f, 99th %.1f, max %.1f, min %.1f' % (key, len(v), np.median(v), np.percentile(v, 95), np.percentile(v, 99), v.max(), v.min()))
        print('NULL false-detection fraction (Wilson 68 % interval in brackets)')
        for th in THRESHOLDS:
            print('   delta_bic > %-3.0f %s' % (th, frac(sum(r['delta_bic'] > th for r in null), len(null))))
        for th in (30.0, 40.0, 50.0, 66.0):
            print('   delta_chi2 > %-3.0f %s' % (th, frac(sum(r['delta_chi2'] > th for r in null), len(null))))
        print('   BIC penalty 7 ln n: median %.1f (range %.1f-%.1f)' % tuple(np.percentile([7 * np.log(r['n']) for r in rows], [50, 0, 100])))
        print('   null best-fit period range %.0f-%.0f d, median ecc %.2f' % (min(r['P'] for r in null), max(r['P'] for r in null), np.median([r['ecc'] for r in null])))
        print('   DR3-like cuts (a0, plx, ecc; no F2)  %s' % frac(sum(r['cuts_all'] for r in null), len(null)))
        for th in THRESHOLDS[1:]:
            print('   delta_bic > %-3.0f and DR3-like cuts %s' % (th, frac(sum(r['delta_bic'] > th and r['cuts_all'] for r in null), len(null))))
        print('   individual cuts: a0 %s | plx %s | ecc %s' % tuple(frac(sum(r[k] for r in null), len(null)) for k in ('cut_a0', 'cut_plx', 'cut_ecc')))
        print('   by separation (delta_bic > 10 / > 25 / cuts):')
        for rho in RHO:
            q = [r for r in null if r['rho'] == rho]
            if not q:
                continue
            print('     rho %3.0f: %d/%d, %d/%d, %d/%d; median delta_bic %.1f, max %.1f' % (rho, sum(r['delta_bic'] > 10 for r in q), len(q), sum(r['delta_bic'] > 25 for r in q), len(q),
                  sum(r['cuts_all'] for r in q), len(q), np.median([r['delta_bic'] for r in q]), max(r['delta_bic'] for r in q)))
        print('   null chi2/n of no-orbit fit: median %.4f' % np.median([r['chi2_red_noorbit'] for r in null]))
    for a0 in WEAK_A0:
        w = [r for r in rows if r['set'] == 'weak' and abs(r['a0'] - a0) < 1e-9]
        if not w:
            continue
        print('WEAK a0 = %.1f mas (n=%d): median dBIC %.1f, median a0 fit %.3f, median sigma %.3f' % (a0, len(w), np.median([r['delta_bic'] for r in w]),
              np.median([r['a0_fit'] for r in w]), np.median([r['sa0'] for r in w])))
        print('   delta_chi2 > 40: detected %s; > 66: %s' % (frac(sum(r['delta_chi2'] > 40 for r in w), len(w)), frac(sum(r['delta_chi2'] > 66 for r in w), len(w))))
        for th in THRESHOLDS:
            hit = [r for r in w if r['delta_bic'] > th]
            print('   delta_bic > %-3.0f detected %s; period within 5%% among them %s' % (th, frac(len(hit), len(w)), frac(sum(r['P_ok'] for r in hit), len(hit)) if hit else 'n/a'))
        print('   DR3-like cuts: detected %s; period right overall %s' % (frac(sum(r['cuts_all'] for r in w), len(w)), frac(sum(r['P_ok'] for r in w), len(w))))
        print('   by separation: ' + ', '.join('%d: dBIC>10 %d/%d P ok %d' % (rho, sum(r['delta_bic'] > 10 for r in w if r['rho'] == rho), sum(r['rho'] == rho for r in w),
                                                              sum(r['P_ok'] for r in w if r['rho'] == rho)) for rho in RHO))


if __name__ == '__main__':
    a = sys.argv
    if a[1] == 'run':
        opt = lambda k, default: a[a.index(k) + 1] if k in a else default
        run(a[2], tuple(opt('--sets', 'null,weak').split(',')), int(opt('--n-null', 15)), int(opt('--n-weak', 8)))
    else:
        summary(a[2], int(a[a.index('--null-per-sep') + 1]) if '--null-per-sep' in a else None)
