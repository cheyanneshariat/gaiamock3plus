"""Centroid route against sample fit on the same mock windows, over separation and flux ratio.  SIMULATION (assumed LSF, 1D windows,
G = 15 binary with P = 400 d, e = 0.3, a0 = 1.5 mas, parallax 5 mas; one comoving neighbor moving 3 mas/yr; priors +-5 mas, +-20 % flux
with random errors of that size, the same for both routes).
    python sample_fit/batch.py run OUT.jsonl N [--lsf-scale S] [--fit-lsf]     (resumable; S = true LSF width / the fitter's, default 1)
    python sample_fit/batch.py summary OUT.jsonl [OUT.jsonl ...]
"""
import os, sys, json, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
RHO = (30.0, 50.0, 100.0, 200.0, 400.0)
FLUX = (0.1, 0.5)


def run(path, n, lsf_scale, fit_lsf):
    import one_system as os1                      # sets the import path and the working directory
    gm, gt, gs = os1.gm, os1.gt, os1.gs
    cf = gm.read_in_C_functions()
    done = {r['seed'] for r in map(json.loads, open(path))} if os.path.exists(path) else set()
    for i, rho in enumerate(RHO):
        for j, f in enumerate(FLUX):
            for k in range(n):
                seed = 1000 * i + 100 * j + k + 1
                if seed in done:
                    continue
                t0 = time.time()
                d, nb, prior, truth = os1.make_system(rho, f, seed, cf, lsf_scale=lsf_scale)
                t, psi, pf, obs, err = gs.window_centroids(d)
                cfit, key, _ = gt.fit_tertiary_cascade(t, psi, pf, obs, err, cf, prior, window=18, binned=False)
                sp = {'dra': prior['dra'], 'ddec': prior['ddec'], 'log10_f': (np.log10(prior['flux_ratio'][0]), 0.2 / np.log(10))}
                sfit = gs.fit_samples(d, gs.start_from_centroid_fit(cfit, d), cf, prior=sp, fit_lsf=fit_lsf)
                ter = cfit['tertiary']['values']
                row = dict(seed=seed, rho=rho, f=f, lsf_scale=lsf_scale, fit_lsf=fit_lsf, truth=dict(a0=truth['a0'], P=truth['period'], f=f),
                           centroid=dict(model=key, P=float(cfit['theta'][5]), a0=float(cfit['a0_mas']), sa0=float(cfit['sigma_a0_mas']),
                                         f=float(ter['flux_ratio']), sf=float(ter.get('flux_ratio_err', np.nan)), chi2_red=float(cfit['chi2'] / cfit['nu'])),
                           samples=dict(P=float(sfit['p'][5]), a0=sfit['a0_mas'], sa0=sfit['sigma_a0_mas'], f=sfit['flux_ratio'], sf=sfit['sigma_flux_ratio'],
                                        chi2_red=sfit['chi2'] / sfit['n'], lsf_scale=float(10 ** sfit['p'][-1]), success=sfit['success']),
                           seconds=time.time() - t0)
                with open(path, 'a') as fh:
                    fh.write(json.dumps(row) + '\n')
                c, s = row['centroid'], row['samples']
                print(f"rho {rho:4.0f} f {f:.1f} seed {seed:5d}: centroid a0 {c['a0']:.3f}+-{c['sa0']:.3f} f {c['f']:.3f} | samples a0 {s['a0']:.3f}+-{s['sa0']:.3f} "
                      f"f {s['f']:.3f}+-{s['sf']:.3f} chi2r {s['chi2_red']:.3f} lsf {s['lsf_scale']:.4f}  {row['seconds']:.0f}s", flush=True)


def summary(paths):
    rows = [json.loads(line) for p in paths for line in open(p)]
    print('a0 z = (fit - true) / sigma for fits with P within 5 %; f error = (fit - true) / true. SIMULATION.')
    print('%5s %4s %3s | %-38s | %-38s' % ('rho', 'f', 'n', 'centroid route: z mean, rms; |f err|', 'sample fit: z mean, rms; |f err|; chi2r'))
    for rho in RHO:
        for f in FLUX:
            sel = [r for r in rows if r['rho'] == rho and r['f'] == f]
            if not sel:
                continue
            cells = []
            for k in ('centroid', 'samples'):
                ok = [r for r in sel if abs(r[k]['P'] / r['truth']['P'] - 1) < 0.05]
                z = np.array([(r[k]['a0'] - r['truth']['a0']) / r[k]['sa0'] for r in ok])
                fe = np.median([abs(r[k]['f'] / f - 1) for r in sel])
                extra = ' %.3f' % np.median([r[k]['chi2_red'] for r in sel]) if k == 'samples' else ''
                cells.append('P ok %2d, z %+.2f, rms %.2f; %4.1f %%%s' % (len(ok), z.mean(), np.sqrt(np.mean(z ** 2)), 100 * fe, extra))
            print('%5.0f %4.1f %3d | %-38s | %-38s' % (rho, f, len(sel), cells[0], cells[1]))


if __name__ == '__main__':
    if sys.argv[1] == 'run':
        scale = float(sys.argv[sys.argv.index('--lsf-scale') + 1]) if '--lsf-scale' in sys.argv else 1.0
        run(sys.argv[2], int(sys.argv[3]), scale, '--fit-lsf' in sys.argv)
    else:
        summary(sys.argv[2:])
