"""Independent LSF domain tests; all outputs are simulations.

Truth combines a published empirical reference with analytic, pixel-integrated
Gaussian/Cauchy components and explicit time/CCD/subsample dependencies. It
never uses the calibration feature basis, fitted coefficients or target noise.
Local target fits test the injected basin only; they are not alias searches.
"""
import os
os.environ['OMP_NUM_THREADS'] = '2'
for _key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[_key] = '1'
import argparse
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import sys
import time
import traceback
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from scipy.special import ndtr
from gaiamock3plus import gaiamock as gm
from gaiamock3plus import gaiamock_samples as gs
from gaiamock3plus import gaiamock_tertiary as gt
from gaiamock3plus.sample_fit import empirical_lsf as el
from gaiamock3plus.sample_fit.readiness_validation import thiele_innes, finite_json

DOMAINS = ('control', 'core', 'wing', 'asymmetry', 'origin', 'colour', 'time', 'ccd', 'phase', 'combined')
NU_GRID = np.array([1.24, 1.48, 1.72])

@lru_cache(maxsize=64)
def _reference(nu, field):
    # Reference is already pixel integrated. No calibration-family function is used.
    return gs.gaia_lsf_density(float(nu), int(field))


def independent_profile(offset, nu, fov, t, ccd, phase, domain):
    """Pixel-integrated positive truth. offset [mas], t [yr], nu [micron^-1].

    Reference normalization is over +/-4000 mas, inherited from digitization.
    Analytic mixture components have infinite support and exact CDF integrals.
    """
    if domain not in DOMAINS:
        raise ValueError('unknown LSF truth domain')
    x = np.asarray(offset, float)
    field = np.broadcast_to(np.asarray(fov)[:, None, None], x.shape)
    epoch = np.broadcast_to(np.asarray(t)[:, None, None], x.shape)
    detector = np.broadcast_to(np.asarray(ccd)[None, :, None], x.shape)
    phase = np.broadcast_to(np.asarray(phase)[..., None], x.shape)
    active = lambda name: domain in (name, 'combined')
    shift = np.zeros_like(x)
    if active('origin'):
        shift += np.where(field == 1, .8, -.6)
    if active('time'):
        shift += .65 * np.sin(2*np.pi*epoch/.73)
    if active('ccd'):
        shift += .22 * (detector - 3.5)
    if active('phase'):
        shift += .55 * np.sin(2*np.pi*phase)
    z = x - shift
    profile = np.empty_like(x)
    for f in (1, 2):
        keep = field == f
        profile[keep] = np.interp(z[keep], gs._GRID01, _reference(float(nu), f), left=0., right=0.)
    # These additive component families are independent of the fitted Gaussian-feature
    # multiplicative basis. Core/wings/skew and nonlinear color are bounded sensitivity
    # amplitudes chosen here; none is a measured Gaia calibration uncertainty.
    components = []
    if active('core'):
        components.append((.025, 'normal', 0., 21.))
    if active('wing'):
        components.append((.025, 'cauchy', 0., 180.))
    if active('asymmetry'):
        components.append((.018, 'normal', 130. * np.where(field == 1, 1., -1.), 45.))
    if active('colour'):
        weight = .035 * np.sin(np.pi * (nu-1.24)/.24)**2
        components.append((weight, 'normal', 75., 38.))
    total = sum(v[0] for v in components)
    profile *= 1. - total
    for weight, kind, center, width in components:
        hi, lo = (z-center+gs.PIX/2)/width, (z-center-gs.PIX/2)/width
        integral = ndtr(hi)-ndtr(lo) if kind == 'normal' else (np.arctan(hi)-np.arctan(lo))/np.pi
        profile += weight * integral
    return profile


def make_star(nu, seed, label, domain, n_transits=24, n_ccd=2, target=False, variance_scale=1.):
    """Independent star/CCD/noise streams; random synthetic full-rank geometry."""
    geom, noise, prior_rng = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(3)]
    t = np.sort(geom.uniform(-2.65, 2.65, n_transits))
    psi = geom.uniform(0, 2*np.pi, n_transits)
    pf = np.sin(2*np.pi*t + .4)
    fov = geom.integers(1, 3, n_transits)
    ccd = np.linspace(0, 7, n_ccd).astype(int)
    matrix = np.column_stack((np.sin(psi), np.cos(psi), pf, t*np.sin(psi), t*np.cos(psi)))
    astro = np.array([0., 0., 5., 3., -4.])
    center = matrix @ astro
    phase_offset = geom.uniform(-gs.PIX/2, gs.PIX/2, (n_transits, n_ccd))
    x = center[:, None, None] + phase_offset[..., None] + (np.arange(18)-8.5)*gs.PIX
    phase = (phase_offset / gs.PIX) % 1
    host_pos = center.copy()
    orbit = dict(P=400., phi_p=.8, ecc=.3)
    A, B, F, G = thiele_innes(1.5, .6, 1., .9)
    neighbor = dict(dra=125., ddec=75., pmra_rel=2., pmdec_rel=-1., f=.3)
    if target:
        X, Y = gt._orbit_basis(t, orbit['P'], orbit['phi_p'], orbit['ecc'], gm.read_in_C_functions())
        host_pos += (B*X+G*Y)*np.sin(psi)+(A*X+F*Y)*np.cos(psi)
    prof = independent_profile(x-host_pos[:,None,None], nu, fov, t, ccd, phase, domain)
    if target:
        pos3 = center + (125.+2*t)*np.sin(psi)+(75.-t)*np.cos(psi)
        prof += .3*independent_profile(x-pos3[:,None,None], 1.36, fov, t, ccd, phase, domain)
    amplitude = gs.counts_for_g(15., 20.) * geom.uniform(.97, 1.03, (n_transits,n_ccd,1))
    background = geom.uniform(15.,25.,(n_transits,n_ccd,1))
    expectation = amplitude*prof + background
    data = dict(x=x, counts=noise.poisson(expectation)+gs.READ_NOISE*noise.normal(size=x.shape),
        sigma=variance_scale*np.sqrt(expectation+gs.READ_NOISE**2), t=t, psi=psi, plx_factor=pf, fov=fov,
        n_counts=float(np.mean(amplitude)), n_samples=18, background=background,
        nu=(float(nu),1.36 if target else float(nu)), window='1d', g_mag=15.)
    truth = dict(astro=astro.tolist(), P=400., a0=1.5, A=A,B=B,F=F,G=G, phi_p=.8,ecc=.3,
        domain=domain, seed=seed, ccd_indices=ccd.tolist(), variance_scale=variance_scale,
        uncertainty='generating conditional Poisson/read standard deviation times variance_scale')
    item = dict(data=data, nu_eff=float(nu), label=label, start=astro+prior_rng.normal(0,.3,5))
    if target:
        start=dict(zip(el.ASTRO_NAMES,item['start']))
        start.update(P=410.,phi_p=.85,ecc=.32,A=A+.05,B=B-.05,F=F+.05,G=G-.05,
            dra=127.,ddec=73.,pmra_rel=2.,pmdec_rel=-1.,log10_f=np.log10(.3),
            log10_N=np.log10(data['n_counts']),background=20.)
        prior = {k:(neighbor[k]+prior_rng.normal(0,2.),2.) for k in ('dra','ddec')}
        prior['log10_f']=(np.log10(.3)+prior_rng.normal(0,.06),.06)
        item.update(start_target=start, prior=prior)
    return item,truth


def jsonable(x):
    if isinstance(x,np.ndarray): return jsonable(x.tolist())
    if isinstance(x,dict): return {str(k):jsonable(v) for k,v in x.items()}
    if isinstance(x,(tuple,list)): return [jsonable(v) for v in x]
    return finite_json(x)


def run(output, domains=DOMAINS, max_nfev=90, targets=3, n_transits=24):
    out=Path(output)
    out.mkdir(parents=True,exist_ok=True)
    config=dict(simulation_only=True, domains=list(domains), max_nfev=max_nfev, targets=targets,
        n_transits=n_transits, training_seeds=[91000+i for i in range(6)],
        holdout_seeds=[92000+i for i in range(4)], target_seeds=[93000+i for i in range(targets)],
        source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in
            (Path(__file__),ROOT/'sample_fit/empirical_lsf.py',ROOT/'gaiamock_samples.py')},
        input_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in
            (ROOT/'data/gaia_edr3_lsf_digitized.csv', ROOT/'data/gaia_edr3_lsf_basis_digitized.csv')},
        geometry='synthetic random scan angles, full 5.3yr span, sinusoidal parallax factor',
        target_inference='local injected-basin fit; near-truth starting orbit; no alias search',
        perturbation_amplitudes='exploratory imposed sensitivity; no measured Gaia instrument uncertainties')
    design=out/'design.json'
    if design.exists():
        if json.loads(design.read_text()) != config: raise ValueError('configuration/source mismatch')
    else: design.write_text(json.dumps(config,indent=2)+'\n')
    ledger=out/'results.jsonl'
    rows=[json.loads(s) for s in ledger.read_text().splitlines()] if ledger.exists() else []
    done={r['domain'] for r in rows}
    for domain in domains:
        if domain in done: continue
        t0=time.monotonic()
        row=dict(domain=domain,simulation_only=True)
        try:
            train=[make_star(nu,91000+i,f'train_{i}',domain,n_transits)[0] for i,nu in enumerate(np.repeat(NU_GRID,2))]
            hold=[make_star(nu,92000+i,f'holdout_{i}',domain,n_transits)[0] for i,nu in enumerate([1.30,1.42,1.54,1.66])]
            cal=el.fit_calibration(train,nu_grid=NU_GRID,max_nfev=max_nfev,
                provenance=dict(kind='SIMULATION', independent_truth=domain, training_and_holdout_disjoint=True))
            el.save_calibration(out/f'calibration_{domain}.npz',cal)
            row['calibration']=cal['metadata']
            row['holdout']=el.evaluate_isolated(hold,cal)
            row['targets']=[]
            for j in range(targets):
                target,truth=make_star(1.48,93000+j,f'target_{j}',domain,max(32,n_transits),target=True)
                comparisons=[]
                for name,model in [('uncalibrated',gs.lsf_model('gaia_edr3')),('calibrated',cal['model'])]:
                    d=dict(target['data'],lsf_model=model)
                    fit=gs.fit_samples(d,target['start_target'],gm.read_in_C_functions(),prior=target['prior'],
                        period_bounds=(250.,650.),window_photometry=True,max_nfev=250)
                    propagation=el.propagate_calibration(fit,d,gm.read_in_C_functions(),cal) if name=='calibrated' else {}
                    sigma=propagation.get('sigma_a0_total') or fit.get('sigma_a0_mas')
                    comparisons.append(dict(model=name,success=fit['success'],P=fit['p'][5],a0=fit.get('a0_mas'),
                        sigma_a0_stat=fit.get('sigma_a0_mas'),sigma_a0_total=propagation.get('sigma_a0_total'),
                        a0_z=(fit.get('a0_mas',np.nan)-1.5)/sigma if sigma else None,
                        chi2_per_dof=fit.get('chi2_per_dof'),propagation_status=propagation.get('status'),
                        active_bounds=fit['active_bounds']))
                row['targets'].append(dict(truth=truth,comparisons=comparisons))
            # Deliberately underestimated supplied errors are checked on the same
            # independent held-out stars. Fitted truth weights remain available.
            wrong_sigma=[]
            for item in hold:
                wrong_sigma.append(dict(item,data=dict(item['data'],sigma=.8*item['data']['sigma'])))
            row['holdout_sigma_80percent']=el.evaluate_isolated(wrong_sigma,cal)
            row['status']='completed'
        except Exception as err:
            row.update(status='exception',error=repr(err),traceback=traceback.format_exc())
        row['elapsed_seconds']=time.monotonic()-t0
        with ledger.open('a') as f: f.write(json.dumps(jsonable(row),allow_nan=False)+'\n')
        print(domain,row['status'],round(row['elapsed_seconds'],2),flush=True)
    plot(out)


def plot(out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.style.use(Path(__file__).with_name('validation.mplstyle'))
    rows=[json.loads(s) for s in (out/'results.jsonl').read_text().splitlines()]
    rows=[r for r in rows if 'holdout' in r]
    if not rows: return
    fig,axes=plt.subplots(1,2,figsize=(12.5,4.8),layout='constrained')
    for i,r in enumerate(rows):
        values=[v['chi2_per_dof'] for v in r['holdout']]
        axes[0].plot(np.full(len(values),i),values,'ko',ms=4)
        for target in r.get('targets',[]):
            for j,c in enumerate(target['comparisons']):
                if j==1 and not c['success']:
                    axes[1].plot(i+.12,.97,'x',color='k',ms=7,transform=axes[1].get_xaxis_transform())
                elif j==1 and c.get('propagation_status')!='local_linear_independent_calibration':
                    axes[1].plot(i+.12,.97,'^',mfc='white',mec='k',ms=6,transform=axes[1].get_xaxis_transform())
                if c.get('a0_z') is not None and c['success'] and (j==0 or c.get('propagation_status')=='local_linear_independent_calibration'):
                    axes[1].plot(i+(-.12 if j==0 else .12),c['a0_z'],'s' if j==0 else 'o',
                        color='0.6' if j==0 else 'k',ms=4)
    axes[0].axhline(1,color='#b2182b',lw=1)
    axes[0].set_ylabel(r'Held-out $\chi^2/\mathrm{dof}$')
    axes[0].set_yscale('log')
    axes[1].axhline(0,color='#b2182b',lw=1)
    axes[1].axhspan(-1,1,color='0.9',zorder=-1)
    axes[1].set_ylabel(r'$(a_{0,\mathrm{fit}}-a_{0,\mathrm{true}})/\sigma_{a_0}$')
    for ax in axes:
        ax.set_xticks(range(len(rows)),[r['domain'] for r in rows],rotation=55,ha='right',fontsize=11)
        ax.set_xlabel('Injected LSF dependence')
    axes[1].plot([],[],'s',color='.6',label='Initial profile')
    axes[1].plot([],[],'ko',label='Independent calibration')
    axes[1].legend(fontsize=10,loc='lower right',bbox_to_anchor=(1.,1.02),ncol=2,columnspacing=1.)
    for suffix in ('png','pdf'): fig.savefig(out/f'lsf_domain_validation.{suffix}',dpi=250)
    plt.close(fig)
    (out/'lsf_domain_validation.caption.txt').write_text('SIMULATION. Four isolated held-out stars per LSF domain. Target points are local injected-basin fits with independent noisy imaging priors. Black target points include first-order calibration covariance in 38 valid local transfers. The upper-edge cross marks one nonconverged target without an uncertainty; the open triangle marks an eccentricity-boundary target with no valid local error. Both remain explicit in the result ledger. These upper-edge markers have no y-coordinate measurement. Grey errors are conditional statistical errors using the initial EDR3 profile. Perturbation amplitudes are imposed sensitivities. All failures and bounds remain in results.jsonl. No global-search or population coverage claim.\n')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',required=True)
    p.add_argument('--domains',nargs='+',choices=DOMAINS,default=list(DOMAINS))
    p.add_argument('--max-nfev',type=int,default=90)
    p.add_argument('--targets',type=int,default=3)
    p.add_argument('--n-transits',type=int,default=24)
    a=p.parse_args()
    run(a.out,a.domains,a.max_nfev,a.targets,a.n_transits)
