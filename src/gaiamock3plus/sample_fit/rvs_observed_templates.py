"""Synthetic RV recovery using fixed observed DR3 rest-frame mean spectra.

The existing instrumental response and noise in each archive template are
conditioned upon. No second convolution is applied. Injected RVs are relative
to the archive rest frame; no new RV or stellar-label measurement is made.
"""
import argparse
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import sys
import time
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS',
            'VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from astropy.io.votable import parse_single_table
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares
from scipy.stats import chi2
from gaiamock3plus.sample_fit.rvs_blend import C_KMS,AL_RV_KMS_PER_MAS

IDS=('458414542551436672','458420177549867392','458456358355233920','458571497836305920')
SCENARIOS=('matched','host_mismatch','neighbor_mismatch','both_mismatch')

@dataclass
class ObservedTemplate:
    source_id: str
    wave_nm: np.ndarray
    flux: np.ndarray
    flux_error: np.ndarray
    metadata: dict
    spline: object


def load_template(path,*,wavelength_medium,reference_frame,expected_source_id=None):
    """Require external convention verification; reject internal missing bins."""
    if wavelength_medium!='vacuum' or reference_frame!='rest':
        raise ValueError('verified vacuum/rest-frame conventions required')
    path=Path(path)
    table=parse_single_table(path)
    data=table.to_table(use_names_over_ids=True)
    if str(data['wavelength'].unit)!='nm':
        raise ValueError('archive wavelength unit must be nm')
    wave=np.asarray(data['wavelength'],float)
    flux=np.asarray(np.ma.filled(data['flux'],np.nan),float)
    err=np.asarray(np.ma.filled(data['flux_error'],np.nan),float)
    if len(wave)!=2401 or not np.allclose(wave,846.+np.arange(2401)*.01,atol=1e-9,rtol=0):
        raise ValueError('expected native DR3 2401-element 846--870 nm grid')
    valid=np.isfinite(flux)&np.isfinite(err)&(err>0)
    index=np.flatnonzero(valid)
    if len(index)<2000 or np.any(~valid[index[0]:index[-1]+1]):
        raise ValueError('insufficient contiguous template support; no gap filling')
    params={p.name:p.value for p in table.params}
    if expected_source_id is not None and str(params['source_id'])!=str(expected_source_id):
        raise ValueError('requested source ID differs from archive header source_id')
    metadata=dict(source_id=str(params['source_id']),raw_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        raw_path=str(path.resolve()),native_bins=len(wave),finite_bins=int(np.sum(valid)),
        excluded_edge_bins=np.flatnonzero(~valid).tolist(),median_flux_error=float(np.median(err[valid])),
        median_signal_to_noise=float(np.median(flux[valid]/err[valid])),
        combined_transits=int(params['combined_transits']),combined_ccds=int(params['combined_ccds']),
        deblended_ccds=int(params['deblended_ccds']),wavelength_medium='vacuum',reference_frame='rest',
        wavelength_unit='nm',flux_unit='dimensionless archive normalization',
        template_noise='conditioned on observed shape; supplied flux_error retained but not propagated')
    return ObservedTemplate(metadata['source_id'],wave[valid],flux[valid],err[valid],metadata,
                            CubicSpline(wave[valid],flux[valid],extrapolate=False))


def shifted_template(template,wave_nm,velocity_kms):
    """Doppler-shift the already convolved empirical shape without extrapolation."""
    v=float(velocity_kms)
    if not np.isfinite(v) or abs(v)>=C_KMS:
        raise ValueError('finite subluminal velocity required')
    rest=np.asarray(wave_nm,float)*np.exp(-np.arctanh(v/C_KMS))
    if np.any(rest<template.wave_nm[0]) or np.any(rest>template.wave_nm[-1]):
        raise ValueError('shift exceeds finite template support; use interior wavelengths')
    return template.spline(rest)


def composite(wave,templates,rv,eta,ratio=.4):
    eta=np.asarray(eta,float)
    if eta.ndim!=2 or eta.shape[1]!=2 or len(templates)!=2 or np.shape(rv)!=(2,) or ratio<0:
        raise ValueError('two templates/RVs, (nscan,2) geometry and nonnegative ratio required')
    out=[]
    for offset in eta:
        a,b=[shifted_template(templates[k],wave,rv[k]+AL_RV_KMS_PER_MAS*offset[k]) for k in range(2)]
        out.append((a+ratio*b)/(1+ratio))
    return np.asarray(out)


def fit_pair(wave,flux,templates,eta,ratio=.4,sigma=.01):
    """Finite multistart constant RV pair. Errors condition on empirical shapes."""
    def residual(rv):
        return ((composite(wave,templates,rv,eta,ratio)-flux)/sigma).ravel()
    solutions=[]
    failures=[]
    for initial in ((0.,0.),(30.,60.),(-30.,60.),(30.,-30.)):
        opt=least_squares(residual,initial,bounds=(-120.,120.),max_nfev=100,
                          diff_step=1e-4,ftol=1e-8,xtol=1e-8,gtol=1e-7)
        if not opt.success:
            failures.append(dict(initial=list(initial),message=opt.message))
            continue
        if any(np.linalg.norm(opt.x-np.asarray(s['optimizer_rv_kms']))<.2 for s in solutions):
            continue
        singular=np.linalg.svd(opt.jac,compute_uv=False)
        rank=int(np.sum(singular>max(singular[0],1e-30)*1e-8))
        bound=bool(np.any(np.minimum(opt.x+120,120-opt.x)<.05))
        cov=np.linalg.inv(opt.jac.T@opt.jac) if rank==2 and not bound else None
        solutions.append(dict(optimizer_rv_kms=opt.x.tolist(),chi2=float(opt.fun@opt.fun),
             rank=rank,boundary=bound,covariance_kms2=None if cov is None else cov.tolist(),nfev=int(opt.nfev)))
    solutions.sort(key=lambda x:x['chi2'])
    if not solutions:
        return dict(status='numerical_failure',solutions=[],failures=failures,rv_kms=None,covariance_kms2=None)
    for s in solutions:s['delta_chi2']=s['chi2']-solutions[0]['chi2']
    b=solutions[0]
    status=('unidentifiable' if b['rank']<2 else 'boundary' if b['boundary'] else
            'multimodal' if any(s['delta_chi2']<=9 for s in solutions[1:]) else 'ok')
    return dict(status=status,solutions=solutions,failures=failures,
        rv_kms=b['optimizer_rv_kms'] if status=='ok' else None,
        covariance_kms2=b['covariance_kms2'] if status=='ok' else None)


def screen(wave,flux,templates,eta,fit):
    flags=[]
    if fit['status']!='ok':flags.append(fit['status'])
    if not fit['solutions']:return dict(accepted=False,flags=flags)
    model=composite(wave,templates,fit['solutions'][0]['optimizer_rv_kms'],eta)
    residual=(flux-model)/.01
    lines=np.zeros(len(wave),bool)
    for center in (850.035,854.444,866.452):
        lines|=np.abs(C_KMS*np.log(wave/center))<180.
    q=float(np.sum(residual**2));dof=residual.size-2
    qline=float(np.sum(residual[:,lines]**2));line_dof=int(np.sum(lines)*len(flux)-2)
    if chi2.sf(q,dof)<.001 or chi2.sf(qline,line_dof)<.001:flags.append('spectral_residuals')
    adjacent=(~lines[:-1])&(~lines[1:])
    a,b=residual[:,:-1][:,adjacent].ravel(),residual[:,1:][:,adjacent].ravel()
    lag=float(np.corrcoef(a,b)[0,1]) if min(np.std(a),np.std(b))>1e-12 else None
    if lag is not None and abs(lag)>.2:flags.append('correlated_residuals_outside_Ca')
    covariance=fit['covariance_kms2']
    errors=None if covariance is None else np.sqrt(np.diag(covariance)).tolist()
    if errors is not None and errors[1]>10:flags.append('weak_neighbor_velocity')
    return dict(accepted=not flags,flags=flags,reduced_chi2=q/dof,line_reduced_chi2=qline/line_dof,
        chi2=q,dof=dof,line_chi2=qline,line_dof=line_dof,lag1_outside_Ca=lag,conditional_sigma_kms=errors)


def plot(out,records,templates):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    with plt.style.context(str(Path(__file__).with_name('validation.mplstyle'))):
        fig,axes=plt.subplots(1,2,figsize=(11,4.2),layout='constrained')
        colors=['k','#2166ac','#b2182b','#4d9221']
        for k,t in enumerate(templates):
            axes[0].plot(t.wave_nm,t.flux+.18*k,color=colors[k],lw=.7,label=('A: injected host','B: injected neighbor','C: replacement host','D: replacement neighbor')[k])
        axes[0].set(xlim=(853.3,855.7),xlabel='Vacuum wavelength [nm]',ylabel='Normalized flux + offset')
        axes[0].legend(fontsize=9,loc='lower center',bbox_to_anchor=(.5,1.02),ncol=2)
        for r in records:
            i=SCENARIOS.index(r['scenario'])
            bias=r['bias_kms'];sig=r['screen'].get('conditional_sigma_kms')
            if bias is None:continue
            x=i+.12*(r['draw']-.5)
            ok=r['screen']['accepted']
            for k,marker in ((0,'o'),(1,'s')):
                axes[1].errorbar(x+.04*(2*k-1),bias[k],yerr=None if sig is None else sig[k],
                    fmt=marker,color='k' if ok else '#b2182b',mfc='none' if k else None,ms=5,capsize=2)
        axes[1].axhline(0,color='.5',lw=.8)
        axes[1].set_xticks(range(4),['Matched','Host replaced','Neighbor replaced','Both replaced'],rotation=25,ha='right',fontsize=10)
        axes[1].set_ylabel(r'Injected RV error [km s$^{-1}$]')
        axes[1].plot([],[],'ko',label='Host')
        axes[1].plot([],[],'ks',mfc='none',label='Neighbor')
        axes[1].legend(fontsize=10,loc='best')
        for ext in ('png','pdf'):fig.savefig(out/('observed_template_recovery.'+ext),dpi=230)
        plt.close(fig)


def run(inputs,out,limit=None,repetitions=2):
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    templates=[load_template(Path(inputs)/(sid+'.xml'),wavelength_medium='vacuum',reference_frame='rest',expected_source_id=sid) for sid in IDS]
    wave=847.+np.arange(2201)*.01
    psi=2*np.pi*np.arange(12)/12
    eta=np.column_stack((np.zeros(12),300*np.sin(psi)+200*np.cos(psi)))
    true_pair=(templates[0],templates[1]);rv=np.array([12.,48.])
    model=composite(wave,true_pair,rv,eta)
    records=[]
    for scenario in SCENARIOS[:limit]:
        pair=(templates[2] if scenario in ('host_mismatch','both_mismatch') else templates[0],
              templates[3] if scenario in ('neighbor_mismatch','both_mismatch') else templates[1])
        for draw in range(repetitions):
            start=time.perf_counter();seed=92500+draw
            flux=model+np.random.default_rng(seed).normal(0,.01,model.shape)
            fit=fit_pair(wave,flux,pair,eta)
            assessment=screen(wave,flux,pair,eta,fit)
            bias=None if fit['rv_kms'] is None else (np.asarray(fit['rv_kms'])-rv).tolist()
            errors=assessment.get('conditional_sigma_kms')
            pulls=None if bias is None or errors is None else (np.asarray(bias)/errors).tolist()
            record=dict(scenario=scenario,draw=draw,noise_seed=seed,fit_template_ids=[p.source_id for p in pair],
                injected_template_ids=[p.source_id for p in true_pair],reference_injected_kms=rv.tolist(),
                fit=fit,screen=assessment,bias_kms=bias,conditional_pull=pulls,elapsed_seconds=time.perf_counter()-start)
            records.append(record)
            (out/'records.json').write_text(json.dumps(records,indent=2)+'\n')
            print(json.dumps(dict(scenario=scenario,draw=draw,status=fit['status'],flags=assessment['flags'],bias=bias,elapsed=record['elapsed_seconds'])),flush=True)
    np.savez_compressed(out/'injected_scene.npz',wavelength_vacuum_nm=wave,model=model,eta_mas=eta,
                       scan_angle_rad=psi,injected_rv_kms=rv)
    metadata=dict(scope='SIMULATED RECOVERY using fixed observed DR3 mean spectral shapes, not actual epoch-RV validation',
        native_release_grid='2401 bins,846--870nm,0.01nm; preserve archived files without resampling',
        fitted_grid='2201 native grid positions,847--869nm; interior support margin for Doppler shifts, no extrapolation',
        template_metadata=[t.metadata for t in templates],noise='new independent Gaussian target sigma=.01 per retained sample; chosen, not calibrated Gaia epoch covariance',
        conditioning='Observed mean template noise/error, resolution, rest-frame calibration and possible astrophysical complexity held fixed. Template flux_error is not propagated.',
        response='No second instrumental convolution; empirical profiles retain archive resolution and broadening',
        velocity='Chosen constant injected velocities12,48km/s relative to archive rest frame; catalog RV is not remeasured',
        geometry='12 constructed scans;neighbor sky offsets300,200mas;unit throughput;RVS continuum ratio.4fixed',
        selection='First4 returned AIP mirror candidates with has_rvs=true,grvs_mag<8,rvs_spec_sig_to_noise>200,rv_nb_deblended_transits=0,ruwe<1.2; no ranking/population sampling',
        labels='rv_template_teff values are catalogue processing-template labels, not established stellar temperatures',
        screen='Same numerical thresholds as analytic study; Ca vacuum centers with +/-180km/s mask. Remaining pixels include real weak lines, so lag1 outside Ca is a residual diagnostic, not a pure continuum-noise measurement.',
        source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (Path(__file__),Path(__file__).with_name('rvs_blend.py'))})
    (out/'metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
    plot(out,records,templates)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs',required=True)
    parser.add_argument('--out',required=True)
    parser.add_argument('--limit',type=int)
    parser.add_argument('--repetitions',type=int,default=2)
    args=parser.parse_args();run(args.inputs,args.out,args.limit,args.repetitions)
