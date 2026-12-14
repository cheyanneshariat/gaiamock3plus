"""Sample fit with its own period search (gaiamock_samples.search_samples), no centroid-fit start.  SIMULATION / INJECTION.
  grid        the systems of batch.py (same seeds; LSF known): compare with batch.py's centroid-started sample fits
  prerelease  the 6 cases of prerelease_injection.py (real DR4 pre-release geometry, simulated windows)
    python sample_fit/search_batch.py grid OUT.jsonl N        (resumable)
    python sample_fit/search_batch.py prerelease OUT.jsonl
    python sample_fit/search_batch.py summary OUT.jsonl [BATCH.jsonl]
"""
import os, sys, json, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def _row(best, info, seconds, **extra):
    return dict(P=float(best['p'][5]), ecc=float(best['p'][7]), a0=best['a0_mas'], sa0=best['sigma_a0_mas'], f=best['flux_ratio'],
                sf=best['sigma_flux_ratio'], chi2_red=best['chi2'] / best['n'], delta_chi2=info['delta_chi2'], delta_bic=info['delta_bic'],
                n_candidates=len(info['candidates']), seconds=seconds, **extra)


def grid(path, n):
    import one_system as os1
    from batch import RHO, FLUX
    gm, gs = os1.gm, os1.gs
    cf = gm.read_in_C_functions()
    done = {r['seed'] for r in map(json.loads, open(path))} if os.path.exists(path) else set()
    for i, rho in enumerate(RHO):
        for j, f in enumerate(FLUX):
            for k in range(n):
                seed = 1000 * i + 100 * j + k + 1
                if seed in done:
                    continue
                t0 = time.time()
                d, nb, prior, truth = os1.make_system(rho, f, seed, cf)
                sp = {'dra': prior['dra'], 'ddec': prior['ddec'], 'log10_f': (np.log10(prior['flux_ratio'][0]), 0.2 / np.log(10))}
                best, info = gs.search_samples(d, cf, prior=sp)
                row = _row(best, info, time.time() - t0, seed=seed, rho=rho, f_true=f, P_true=truth['period'], a0_true=truth['a0'])
                with open(path, 'a') as fh:
                    fh.write(json.dumps(row) + '\n')
                print('rho %4.0f f %.1f seed %5d: P %7.1f a0 %.3f+-%.3f f %.3f chi2r %.4f dchi2 %.0f  %.0fs'
                      % (rho, f, seed, row['P'], row['a0'], row['sa0'], row['f'], row['chi2_red'], row['delta_chi2'], row['seconds']), flush=True)


def prerelease(path):
    import prerelease_injection as pi
    gm, gt, gs = pi.gm, pi.gt, pi.gs
    cf = gm.read_in_C_functions()
    rows = []
    for sid, label in pi.SOURCES.items():
        tr = pi.truth_from_prerelease(sid, cf)
        X, Y = gt._orbit_basis(tr['t'], tr['P'], tr['phi'], tr['ecc'], cf)
        x1, y1 = tr['B'] * X + tr['G'] * Y, tr['A'] * X + tr['F'] * Y
        for k, (rho, f) in enumerate(pi.NEIGHBORS):
            t0 = time.time()
            rng = np.random.default_rng(sid % 100000 + k)              # the same draws as prerelease_injection.py
            pa, vpa = rng.uniform(0, 2 * np.pi), rng.uniform(0, 2 * np.pi)
            nb = dict(dra=rho * np.sin(pa), ddec=rho * np.cos(pa), flux_ratio=f, pmra_rel=2.0 * np.sin(vpa), pmdec_rel=2.0 * np.cos(vpa), dplx=0.0)
            d = gs.simulate_windows(tr['t'], tr['psi'], tr['pf'], tr['astro'], (x1, y1), nb, tr['g_mag'], rng)
            prior = dict(dra=(nb['dra'] + 5 * rng.normal(), 5.0), ddec=(nb['ddec'] + 5 * rng.normal(), 5.0), flux_ratio=(f * (1 + 0.2 * rng.normal()), 0.2 * f))
            sp = {'dra': prior['dra'], 'ddec': prior['ddec'], 'log10_f': (np.log10(prior['flux_ratio'][0]), 0.2 / np.log(10))}
            best, info = gs.search_samples(d, cf, prior=sp)
            row = _row(best, info, time.time() - t0, source_id=sid, label=label, rho=rho, f_true=f, P_true=tr['P'], a0_true=tr['a0'])
            rows.append(row)
            print('%-28s rho %3.0f: true P %.1f a0 %.3f | search P %.1f a0 %.3f+-%.3f f %.3f chi2r %.4f dchi2 %.0f  %.0fs'
                  % (label, rho, tr['P'], tr['a0'], row['P'], row['a0'], row['sa0'], row['f'], row['chi2_red'], row['delta_chi2'], row['seconds']), flush=True)
    with open(path, 'w') as fh:
        fh.write('\n'.join(json.dumps(r) for r in rows) + '\n')


def summary(path, batch_path=None):
    rows = [json.loads(line) for line in open(path)]
    ok = [r for r in rows if abs(r['P'] / r['P_true'] - 1) < 0.05]
    z = np.array([(r['a0'] - r['a0_true']) / r['sa0'] for r in ok])
    print('period search on the samples: P right %d/%d, a0 z mean %+.2f rms %.2f, |z|>3: %d, median time %.0f s'
          % (len(ok), len(rows), z.mean(), np.sqrt(np.mean(z ** 2)), np.sum(np.abs(z) > 3), np.median([r['seconds'] for r in rows])))
    for r in rows:
        if abs(r['P'] / r['P_true'] - 1) >= 0.05:
            print('   wrong P: %s' % {k: r[k] for k in ('seed', 'source_id', 'rho', 'f_true', 'P', 'P_true', 'chi2_red') if k in r})
    if batch_path:
        old = {r['seed']: r for r in map(json.loads, open(batch_path))}
        bad = [s for s, r in old.items() if abs(r['samples']['P'] / 400 - 1) >= 0.05]
        print('centroid-started sample fit (batch.py): P wrong for seeds', bad)


if __name__ == '__main__':
    if sys.argv[1] == 'grid':
        grid(sys.argv[2], int(sys.argv[3]))
    elif sys.argv[1] == 'prerelease':
        prerelease(sys.argv[2])
    else:
        summary(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None)
