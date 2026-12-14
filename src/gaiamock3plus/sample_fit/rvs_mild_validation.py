"""Paired mild-mismatch injections with fixed observed DR3 mean spectral shapes.

No actual epoch RV is measured. Template noise, calibration and response are
conditioned upon. Joint errors propagate independent noisy geometry/RVS-ratio
measurements, conditional on the fixed fitted spectra and local Gaussian basin.
"""
import argparse
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import sys
import time
for _key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS',
             'VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_key]='1'
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares
from scipy.stats import beta, chi2
from gaiamock3plus.sample_fit.rvs_observed_templates import (IDS, load_template, composite,
    fit_pair, C_KMS)

# Fixed before evaluation. These are sensitivities, not measured populations.
SCENARIOS = (
    ('matched',0.,False), ('morph_005',.005,False),
    ('morph_015',.015,False), ('morph_030',.03,False),
    ('geometry_flux',0.,True), ('combined',.015,True))
SIGMA_FLUX=.01
TRUTH_RV=np.array([12.,48.])
TRUTH_EXTERNAL=np.array([300.,200.,np.log(.4)])
PRIOR_SIGMA=np.array([1.,1.,.02])
STARTS=((0.,0.),(30.,60.),(-30.,60.),(30.,-30.))


def morph_template(base,alternate,fraction):
    """Convex normalized-flux interpolation on shared finite native bins.

    A morph fraction is a chosen shape perturbation, with no atmospheric-label
    interpretation. No smoothing, extra convolution or template-noise model.
    """
    if not 0<=fraction<=1:
        raise ValueError('morph fraction must lie in [0,1]')
    common=base.wave_nm[(base.wave_nm>=alternate.wave_nm[0])&
                        (base.wave_nm<=alternate.wave_nm[-1])]
    a=base.spline(common);b=alternate.spline(common)
    flux=(1-fraction)*a+fraction*b
    # Retained only as a shape-object field; these are not propagated errors.
    err=np.full(len(common),np.nan)
    return replace(base,source_id=f'morph({base.source_id},{alternate.source_id},{fraction})',
                   wave_nm=common,flux=flux,flux_error=err,
                   spline=CubicSpline(common,flux,extrapolate=False))


def geometry(psi,external):
    external=np.asarray(external,float)
    return np.column_stack((np.zeros(len(psi)),
        external[0]*np.sin(psi)+external[1]*np.cos(psi)))


def joint_residual(parameters,wave,flux,pair,psi,measurement,prior_sigma):
    """Spectral likelihood plus one shared independent external measurement.

    log ratio gives a positive RVS continuum ratio. There is one sky offset
    pair and one ratio for all scans. Spectral and external noises are separate.
    """
    rv=parameters[:2];external=parameters[2:]
    model=composite(wave,pair,rv,geometry(psi,external),np.exp(external[2]))
    return np.concatenate((((model-flux)/SIGMA_FLUX).ravel(),
                           (external-measurement)/prior_sigma))


def fit_joint(wave,flux,pair,psi,measurement,prior_sigma=PRIOR_SIGMA):
    solutions=[];failures=[]
    bounds=(np.array([-120.,-120.,250.,150.,-2.5]),
            np.array([120.,120.,350.,250.,0.]))
    for start in STARTS:
        opt=least_squares(joint_residual,np.r_[start,measurement],
            args=(wave,flux,pair,psi,measurement,prior_sigma),bounds=bounds,
            max_nfev=100,diff_step=1e-4,ftol=1e-8,xtol=1e-8,gtol=1e-7)
        if not opt.success:
            failures.append(dict(initial=list(start),message=opt.message));continue
        if any(np.linalg.norm(opt.x[:2]-np.asarray(s['optimizer_rv_kms']))<.2 for s in solutions):
            continue
        singular=np.linalg.svd(opt.jac,compute_uv=False)
        rank=int(np.sum(singular>max(singular[0],1e-30)*1e-8))
        boundary=bool(np.any(np.minimum(opt.x-bounds[0],bounds[1]-opt.x)<1e-4))
        covariance=np.linalg.inv(opt.jac.T@opt.jac) if rank==5 and not boundary else None
        solutions.append(dict(optimizer_rv_kms=opt.x[:2].tolist(),external=opt.x[2:].tolist(),
            chi2=float(opt.fun@opt.fun),rank=rank,boundary=boundary,nfev=int(opt.nfev),
            full_covariance=None if covariance is None else covariance.tolist()))
    solutions.sort(key=lambda s:s['chi2'])
    if not solutions:
        return dict(status='numerical_failure',solutions=[],failures=failures,
                    rv_kms=None,covariance_kms2=None)
    for s in solutions:s['delta_chi2']=s['chi2']-solutions[0]['chi2']
    best=solutions[0]
    status=('unidentifiable' if best['rank']<5 else 'boundary' if best['boundary'] else
            'multimodal' if any(s['delta_chi2']<=9 for s in solutions[1:]) else 'ok')
    cov=best['full_covariance']
    return dict(status=status,solutions=solutions,failures=failures,
        rv_kms=best['optimizer_rv_kms'] if status=='ok' else None,
        covariance_kms2=None if cov is None or status!='ok' else np.asarray(cov)[:2,:2].tolist())


def assess(wave,flux,pair,eta,ratio,fit,spectral_parameters=2):
    """Frozen old screen thresholds; evaluate the actual fitted RVS ratio.

    The old observed-template screen hard-coded ratio=.4. Its thresholds are
    retained here while ensuring residuals use the model that was fitted.
    Joint spectral residual degrees of freedom subtract five fitted parameters.
    The independent external-prior residuals are not used in spectral screening.
    """
    flags=[]
    if fit['status']!='ok':flags.append(fit['status'])
    if not fit['solutions']:return dict(accepted=False,flags=flags)
    model=composite(wave,pair,fit['solutions'][0]['optimizer_rv_kms'],eta,ratio)
    residual=(flux-model)/SIGMA_FLUX
    lines=np.zeros(len(wave),bool)
    for center in (850.035,854.444,866.452):
        lines|=np.abs(C_KMS*np.log(wave/center))<180.
    q=float(np.sum(residual**2));dof=residual.size-spectral_parameters
    qline=float(np.sum(residual[:,lines]**2));line_dof=int(np.sum(lines)*len(flux)-spectral_parameters)
    if chi2.sf(q,dof)<.001 or chi2.sf(qline,line_dof)<.001:flags.append('spectral_residuals')
    adjacent=(~lines[:-1])&(~lines[1:])
    a,b=residual[:,:-1][:,adjacent].ravel(),residual[:,1:][:,adjacent].ravel()
    lag=float(np.corrcoef(a,b)[0,1]) if min(np.std(a),np.std(b))>1e-12 else None
    if lag is not None and abs(lag)>.2:flags.append('correlated_residuals_outside_Ca')
    covariance=fit['covariance_kms2']
    errors=None if covariance is None else np.sqrt(np.diag(covariance)).tolist()
    if errors is not None and errors[1]>10:flags.append('weak_neighbor_velocity')
    return dict(accepted=not flags,flags=flags,reduced_chi2=q/dof,
        line_reduced_chi2=qline/line_dof,chi2=q,dof=dof,line_chi2=qline,line_dof=line_dof,
        lag1_outside_Ca=lag,conditional_sigma_kms=errors)


def exact_fraction(k,n):
    """Descriptive exact 95% binomial interval, not population calibration."""
    return dict(k=int(k),n=int(n),fraction=None if n==0 else k/n,
        interval95=None if n==0 else [0. if k==0 else float(beta.ppf(.025,k,n-k+1)),
                                     1. if k==n else float(beta.ppf(.975,k+1,n-k))])


def summarize(records):
    summary={}
    for name,_,_ in SCENARIOS:
        rows=[r for r in records if r['scenario']==name]
        if not rows:continue
        summary[name]={}
        for method in ('fixed','joint'):
            entries=[r[method] for r in rows]
            available=[x for x in entries if x['pull'] is not None]
            bad=lambda x: max(abs(v) for v in x['pull'])>3
            accepted=[x for x in available if x['screen']['accepted']]
            summary[name][method]=dict(attempted=len(rows),
                available=len(available),unavailable=len(rows)-len(available),
                accepted=exact_fraction(sum(x['screen']['accepted'] for x in entries),len(rows)),
                discrepant=exact_fraction(sum(bad(x) for x in available),len(available)),
                false_accept_all=exact_fraction(sum(x['screen']['accepted'] and bad(x) for x in available),len(rows)),
                false_accept_given_discrepant=exact_fraction(sum(x['screen']['accepted'] and bad(x) for x in available),sum(bad(x) for x in available)),
                false_reject_all=exact_fraction(sum(not x['screen']['accepted'] and not bad(x) for x in available),len(rows)),
                false_reject_given_nondiscrepant=exact_fraction(sum(not x['screen']['accepted'] and not bad(x) for x in available),sum(not bad(x) for x in available)),
                accepted_max_abs_bias_kms=None if not accepted else np.max(np.abs([x['bias_kms'] for x in accepted]),axis=0).tolist(),
                accepted_max_abs_pull=None if not accepted else np.max(np.abs([x['pull'] for x in accepted]),axis=0).tolist(),
                contained_1sigma=[exact_fraction(sum(abs(x['pull'][j])<=1 for x in available),len(available)) for j in range(2)],
                contained_1p96sigma=[exact_fraction(sum(abs(x['pull'][j])<=1.96 for x in available),len(available)) for j in range(2)])
    return summary


def pack_result(fit,screen):
    rv=fit['rv_kms'];errors=screen.get('conditional_sigma_kms')
    bias=None if rv is None else (np.asarray(rv)-TRUTH_RV).tolist()
    return dict(fit=fit,screen=screen,bias_kms=bias,
                pull=None if bias is None or errors is None else (np.asarray(bias)/errors).tolist())


def plot(out,records):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    labels=['Matched','Morph 0.005','Morph 0.015','Morph 0.030','Geometry / flux','Combined']
    with plt.style.context(str(Path(__file__).with_name('validation.mplstyle'))):
        fig,axes=plt.subplots(2,1,figsize=(10,7.5),sharex=True,layout='constrained')
        for i,(name,_,_) in enumerate(SCENARIOS):
            rows=[r for r in records if r['scenario']==name]
            for r in rows:
                for method,offset,color,marker in (('fixed',-.12,'k','o'),('joint',.12,'#2166ac','s')):
                    result=r[method]
                    if result['pull'] is None:continue
                    x=i+offset+.025*(r['draw']-2.5)
                    for j in range(2):
                        axes[j].plot(x,result['pull'][j],marker=marker,ms=5,linestyle='none',
                            color=color,mfc=color if result['screen']['accepted'] else 'none')
        for j,ax in enumerate(axes):
            ax.axhline(0,color='.6',lw=.7)
            for sign in (-1,1):ax.axhline(3*sign,color='.5',ls='--',lw=.8)
            ax.set_ylabel(('Host' if j==0 else 'Neighbor')+' RV error / reported '+r'$\sigma$')
        axes[0].plot([],[],'ko',label='Fixed external measurements')
        axes[0].plot([],[],'s',color='#2166ac',label='Joint external uncertainties')
        axes[0].plot([],[],'o',color='.5',mfc='none',label='Rejected by spectral screen')
        axes[0].legend(loc='best',fontsize=10)
        axes[1].set_xticks(range(6),labels,rotation=20,ha='right')
        axes[1].set_xlim(-.5,5.5)
        for ext in ('png','pdf'):fig.savefig(out/('mild_rv_validation.'+ext),dpi=250)
        plt.close(fig)


def run(inputs,out,repetitions=6,limit=None):
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    ts=[load_template(Path(inputs)/(sid+'.xml'),wavelength_medium='vacuum',
        reference_frame='rest',expected_source_id=sid) for sid in IDS]
    pair=tuple(ts[:2]);wave=847.+np.arange(2201)*.01
    psi=2*np.pi*np.arange(12)/12
    eta=geometry(psi,TRUTH_EXTERNAL)
    design=dict(scenarios=[dict(name=n,morph_fraction=f,uncertain_external=u) for n,f,u in SCENARIOS[:limit]],
        repetitions=repetitions,prior_sigma=PRIOR_SIGMA.tolist(),truth_external=TRUTH_EXTERNAL.tolist(),
        truth_rv_kms=TRUTH_RV.tolist(),noise_sigma=SIGMA_FLUX,
        seed_policy='paired target noise 159000+draw and independent shared external noise 161000+draw; repeated across groups',
        screen='frozen legacy thresholds: p<.001 overall or Ca, |lag1|>.2 outside Ca, neighbor error>10km/s, rank/boundary/mode; ratio residual evaluation corrected for non-.4 fitted ratio',
        discrepancy='either component |estimate-truth|>3 reported local sigma; diagnostic definition fixed before evaluation',
        uncertainty='Joint RV covariance is the RV block of inverse full joint Gauss-Newton Hessian including independent geometry and log RVS-ratio priors. Template errors, archived template noise/calibration, nonlocal modes remain conditional.',
        scope='Constructed constant-velocity synthetic blends using fixed observed DR3 mean shapes; no actual epoch-RV or global interval validation.',
        external_prior='Chosen independent noisy measurements of one shared deltaRA*,deltaDec [mas] and log RVS continuum ratio. Not G-band astrometric flux ratio. No template-error prior is invented.',
        metadata=[t.metadata for t in ts],
        source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (Path(__file__),Path(__file__).with_name('rvs_observed_templates.py'),Path(__file__).with_name('rvs_blend.py'))})
    (out/'design.json').write_text(json.dumps(design,indent=2)+'\n')
    records=[]
    for name,fraction,uncertain in SCENARIOS[:limit]:
        truth_pair=tuple(morph_template(ts[k],ts[k+2],fraction) for k in range(2))
        model=composite(wave,truth_pair,TRUTH_RV,eta,.4)
        for draw in range(repetitions):
            start=time.perf_counter()
            external_error=np.random.default_rng(161000+draw).normal(size=3)*PRIOR_SIGMA
            measured=TRUTH_EXTERNAL+(external_error if uncertain else 0)
            # Exact-external matched/morph rows have no independent prior noise;
            # their joint fit uses effectively fixed external constraints. Only
            # uncertain_external rows test propagation of noisy measurements.
            sig=PRIOR_SIGMA if uncertain else PRIOR_SIGMA*1e-4
            flux=model+np.random.default_rng(159000+draw).normal(0,SIGMA_FLUX,model.shape)
            fixed=fit_pair(wave,flux,pair,geometry(psi,measured),np.exp(measured[2]),SIGMA_FLUX)
            fixed_screen=assess(wave,flux,pair,geometry(psi,measured),np.exp(measured[2]),fixed)
            joint=fit_joint(wave,flux,pair,psi,measured,sig)
            fitted_external=np.asarray(joint['solutions'][0]['external']) if joint['solutions'] else measured
            joint_screen=assess(wave,flux,pair,geometry(psi,fitted_external),np.exp(fitted_external[2]),joint,5)
            record=dict(scenario=name,draw=draw,morph_fraction=fraction,
                external_measurement=measured.tolist(),external_sigma=sig.tolist(),
                noise_seed=159000+draw,external_seed=161000+draw,
                fixed=pack_result(fixed,fixed_screen),joint=pack_result(joint,joint_screen),
                elapsed_seconds=time.perf_counter()-start)
            records.append(record)
            (out/'records.json').write_text(json.dumps(records,indent=2)+'\n')
            print(json.dumps(dict(scenario=name,draw=draw,
                accepted=[record[m]['screen']['accepted'] for m in ('fixed','joint')],
                bias=[record[m]['bias_kms'] for m in ('fixed','joint')],elapsed=record['elapsed_seconds'])),flush=True)
    (out/'summary.json').write_text(json.dumps(summarize(records),indent=2)+'\n')
    np.savez_compressed(out/'injection_scene.npz',wavelength_vacuum_nm=wave,
                       psi_rad=psi,eta_mas=eta,rv_kms=TRUTH_RV)
    plot(out,records)
    return records

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inputs',required=True);p.add_argument('--out',required=True)
    p.add_argument('--repetitions',type=int,default=6);p.add_argument('--limit',type=int)
    p.add_argument('--plot-only',action='store_true')
    args=p.parse_args()
    if args.plot_only:
        plot(Path(args.out),json.loads((Path(args.out)/'records.json').read_text()))
    else:run(args.inputs,args.out,args.repetitions,args.limit)
