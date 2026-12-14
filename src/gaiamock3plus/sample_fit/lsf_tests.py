"""Does the sample fit survive a wrong LSF?  SIMULATION (colour LSF and shape basis of gaiamock_samples; G = 15 binary, P = 400 d,
a0 = 1.5 mas; neighbor at 50, 100, 200 mas with flux ratio 0.3; 4 seeds each; priors +-5 mas, +-20 % flux as batch.py).
Scenarios (truth -> fits):
  colour    binary nu_eff 1.60, neighbor 1.25 (a red neighbor)      -> both stars at the default 1.43 (colour-blind) | the true colours
  family    aberrations (40, -30, 25) nm, blur 24 mas, top-hat 15 mas -> nominal LSF | nominal + 4 fitted shape modes
  gauss     Gaussian LSF, sigma 38 mas at nu 1.43 (no diffraction wings, outside the family) -> nominal LSF | nominal + 4 shape modes
    python sample_fit/lsf_tests.py run OUT.jsonl [SCENARIO ...]      (resumable)
    python sample_fit/lsf_tests.py summary OUT.jsonl
"""
import os, sys, json, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
RHO, F_RATIO, SEEDS = (50.0, 100.0, 200.0), 0.3, (1, 2, 3, 4)
SCENARIOS = {
    'colour': dict(colours=(1.60, 1.25), lsf_truth=None, fits=[('colour-blind (1.43, 1.43)', (1.43, 1.43), False), ('true colours', None, False)]),
    'family': dict(colours=(1.43, 1.43), lsf_truth=dict(aberration_nm=(40.0, -30.0, 25.0), smear_mas=24.0, tdi_mas=15.0),
                   fits=[('nominal LSF', None, False), ('nominal + 4 shape modes', None, True)]),
    'gauss': dict(colours=(1.43, 1.43), lsf_truth=dict(gauss_sigma_mas=38.0), fits=[('nominal LSF', None, False), ('nominal + 4 shape modes', None, True)]),
}


def run(path, names):
    import one_system as os1
    gm, gt, gs = os1.gm, os1.gt, os1.gs
    cf = gm.read_in_C_functions()
    done = {(r['scenario'], r['seed'], r['rho']) for r in map(json.loads, open(path))} if os.path.exists(path) else set()
    for name in names:
        sc = SCENARIOS[name]
        for rho in RHO:
            for seed in SEEDS:
                if (name, seed, rho) in done:
                    continue
                t0 = time.time()
                rng = np.random.default_rng(seed)
                np.random.seed(seed)
                d, nb, prior, truth = os1.make_system(rho, F_RATIO, seed, cf, colours=sc['colours'], lsf_truth=sc['lsf_truth'])
                row = dict(scenario=name, seed=seed, rho=rho, f=F_RATIO, truth=dict(a0=truth['a0'], P=truth['period']), fits=[])
                for label, nu_fit, shape in sc['fits']:
                    d['nu'] = d['nu_true'] if nu_fit is None else nu_fit
                    t, psi, pf, obs, err = gs.window_centroids(d)
                    cfit, key, _ = gt.fit_tertiary_cascade(t, psi, pf, obs, err, cf, prior, window=18, binned=False)
                    sp = {'dra': prior['dra'], 'ddec': prior['ddec'], 'log10_f': (np.log10(prior['flux_ratio'][0]), 0.2 / np.log(10))}
                    s = gs.fit_samples(d, gs.start_from_centroid_fit(cfit, d), cf, prior=sp, fit_lsf_shape=shape)
                    row['fits'].append(dict(label=label, P=float(s['p'][5]), a0=s['a0_mas'], sa0=s['sigma_a0_mas'], f=s['flux_ratio'], sf=s['sigma_flux_ratio'],
                                            chi2_red=s['chi2'] / s['n'], coeffs=[float(v) for v in s['p'][gs.NAMES.index('lsf_a1'):]],
                                            centroid_a0=float(cfit['a0_mas']), centroid_sa0=float(cfit['sigma_a0_mas'])))
                row['seconds'] = time.time() - t0
                with open(path, 'a') as fh:
                    fh.write(json.dumps(row) + '\n')
                print('%-7s rho %3.0f seed %d: ' % (name, rho, seed) + ' | '.join('%s: a0 %.3f+-%.3f f %.3f chi2r %.3f' % (q['label'], q['a0'], q['sa0'], q['f'], q['chi2_red'])
                                                                                for q in row['fits']) + '  %.0fs' % row['seconds'], flush=True)


def summary(path):
    rows = [json.loads(line) for line in open(path)]
    print('a0 z = (fit - 1.5) / sigma over fits with P within 5 %; f error relative; SIMULATION.')
    for name in SCENARIOS:
        sel = [r for r in rows if r['scenario'] == name]
        if not sel:
            continue
        for i, (label, _, _) in enumerate(SCENARIOS[name]['fits']):
            q = [r['fits'][i] for r in sel]
            ok = [x for x, r in zip(q, sel) if abs(x['P'] / r['truth']['P'] - 1) < 0.05]
            z = np.array([(x['a0'] - 1.5) / x['sa0'] for x in ok])
            fe = np.array([abs(x['f'] / F_RATIO - 1) for x in q])
            print('%-7s %-28s n %2d  P ok %2d  a0 z mean %+.2f rms %.2f  |z|>3: %2d  median |f err| %5.1f %%  median chi2/n %.3f'
                  % (name, label, len(q), len(ok), z.mean(), np.sqrt(np.mean(z ** 2)), np.sum(np.abs(z) > 3), 100 * np.median(fe), np.median([x['chi2_red'] for x in q])))


if __name__ == '__main__':
    if sys.argv[1] == 'run':
        run(sys.argv[2], sys.argv[3:] or list(SCENARIOS))
    else:
        summary(sys.argv[2])
