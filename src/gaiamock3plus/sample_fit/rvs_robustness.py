"""Bounded analytic-spectrum stress tests. This is not stellar-library validation.

Vacuum wavelengths follow the existing illustrative line centers. AC extraction,
color slopes, atmosphere perturbations and AR(1) noise are chosen experiments,
not calibrated Gaia responses. Contaminated RVs never enter the clean-RV fitter.
"""
import argparse
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import sys
import time

for _key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
             'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_key] = '1'
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from scipy.optimize import least_squares
from scipy.special import ndtr
from scipy.stats import chi2
from gaiamock3plus.sample_fit.rvs_blend import (SyntheticTemplate, analytic_template, template_flux,
    composite_spectrum, fit_two_velocities, fit_single_velocity, C_KMS, AL_RV_KMS_PER_MAS)

SCENARIOS = ('matched_control', 'template_mismatch', 'geometry_flux_uncertainty',
             'spectral_color', 'window_losses', 'correlated_noise',
             'host_orbit', 'neighbor_orbit', 'combined_mismatch', 'featureless_neighbor')
LABELS = ('Matched', 'Templates', 'Geometry / flux', 'Spectral color',
          'Window loss', 'Correlated noise', 'Host varying', 'Neighbor varying',
          'Combined', 'Featureless')


def extraction_throughput(ac_mas, half_width_mas=300., sigma_mas=120.):
    """Gaussian cross-scan fraction in [-half_width,+half_width], assumed only."""
    x = np.asarray(ac_mas, float)
    if half_width_mas <= 0 or sigma_mas <= 0 or np.any(~np.isfinite(x)):
        raise ValueError('finite positions and positive extraction dimensions required')
    return ndtr((half_width_mas - x) / sigma_mas) - ndtr((-half_width_mas - x) / sigma_mas)


def perturbed_template(template, rng):
    """Independent line depths/widths/centers; no stellar-parameter interpretation."""
    n = len(template.centers_nm)
    centers = np.asarray(template.centers_nm) * np.exp(rng.normal(0., .4, n) / C_KMS)
    depths = np.clip(np.asarray(template.depths) * np.exp(rng.normal(0., .18, n)), .001, .90)
    widths = np.asarray(template.intrinsic_sigma_kms) * np.exp(rng.normal(0., .20, n))
    return SyntheticTemplate(template.name + '_perturbed', tuple(centers), tuple(depths), tuple(widths))


def ar1_noise(shape, sigma, rho, rng):
    """Stationary Gaussian AR(1), marginal per-pixel standard deviation sigma."""
    if sigma <= 0 or abs(rho) >= 1:
        raise ValueError('positive sigma and |rho|<1 required')
    noise = rng.normal(size=shape) * sigma
    for k in range(1, shape[-1]):
        noise[..., k] = rho * noise[..., k-1] + np.sqrt(1-rho*rho) * noise[..., k]
    return noise


def time_variable_composite(wave, templates, velocities, eta, ratios, throughput, color_slope=0.):
    """Independent per-scan velocities and wavelength-dependent continuum ratio."""
    velocities = np.asarray(velocities, float)
    eta = np.asarray(eta, float)
    throughput = np.asarray(throughput, float)
    ratios = np.broadcast_to(np.asarray(ratios, float), (len(eta),))
    if velocities.shape != eta.shape or eta.shape != throughput.shape or eta.ndim != 2 or eta.shape[1] != 2:
        raise ValueError('velocities, geometry and throughput must be (nscan,2)')
    if np.any(~np.isfinite(velocities)) or np.any(throughput < 0) or np.any(ratios < 0):
        raise ValueError('finite velocities and nonnegative light required')
    color = np.exp(color_slope * (wave - 858.) / 12.)
    flux = []
    for k in range(len(eta)):
        a, b = [template_flux(wave, templates[j], velocities[k,j] + AL_RV_KMS_PER_MAS * eta[k,j]) for j in range(2)]
        weights = ratios[k] * color * throughput[k,1]
        total = throughput[k,0] + weights
        if np.any(total <= 0):
            raise ValueError('positive received continuum required')
        flux.append((throughput[k,0] * a + weights * b) / total)
    return np.asarray(flux)


def whiten_ar1(residual, rho):
    """Exact stationary AR(1) whitening, unit marginal variance per pixel."""
    if abs(rho) >= 1:
        raise ValueError('|rho|<1 required')
    z = np.asarray(residual, float).copy()
    z[...,1:] = (residual[...,1:] - rho * residual[...,:-1]) / np.sqrt(1-rho*rho)
    return z


def fit_known_ar1(wave, flux, templates, eta, ratio, rho):
    """Small fixed-template comparison using known injected AR(1) covariance.

    The first pixel uses the stationary marginal likelihood. The normalization
    is constant because rho and sigma=.01 are conditioned upon. No noise
    parameters or external position/flux measurements are inferred here.
    """
    def residual(v):
        model = composite_spectrum(wave,templates,v,eta,ratio)
        return whiten_ar1((model-flux)/.01,rho).ravel()
    solutions=[]
    failures=[]
    for start in ((0.,0.),(30.,60.),(-30.,60.),(30.,-30.)):
        fit=least_squares(residual,start,bounds=(-120.,120.),max_nfev=150,
                          diff_step=1e-4,ftol=1e-9,xtol=1e-8,gtol=1e-7)
        if not fit.success:
            failures.append(dict(start=list(start),message=fit.message))
            continue
        if any(np.linalg.norm(fit.x-np.asarray(s['rv_kms']))<.2 for s in solutions):
            continue
        singular=np.linalg.svd(fit.jac,compute_uv=False)
        rank=int(np.sum(singular>max(singular[0],1e-30)*1e-8))
        boundary=bool(np.any(np.minimum(fit.x+120.,120.-fit.x)<.05))
        cov=np.linalg.inv(fit.jac.T@fit.jac) if rank==2 and not boundary else None
        solutions.append(dict(rv_kms=fit.x.tolist(),chi2=float(fit.fun@fit.fun),rank=rank,
                boundary=boundary,covariance_kms2=None if cov is None else cov.tolist()))
    solutions.sort(key=lambda s:s['chi2'])
    if not solutions:
        return dict(status='numerical_failure',solutions=[],failures=failures,rv_kms=None,covariance_kms2=None)
    for solution in solutions:
        solution['delta_chi2']=solution['chi2']-solutions[0]['chi2']
    best=solutions[0]
    status=('unidentifiable' if best['rank']<2 else 'boundary' if best['boundary'] else
            'multimodal' if any(s['delta_chi2']<=9 for s in solutions[1:]) else 'ok')
    return dict(status=status,solutions=solutions,failures=failures,
        rv_kms=best['rv_kms'] if best['rank']==2 else None,
        covariance_kms2=best['covariance_kms2'] if status=='ok' else None)


def assess_fit(wave, flux, sigma, fit, templates, eta, ratio, noise_rho=0.):
    """Screening only. Thresholds are declared diagnostics, without calibration."""
    flags = []
    if fit['status'] != 'ok':
        flags.append(fit['status'])
    best = fit['solutions'][0] if fit['solutions'] else None
    if best is None:
        return dict(accepted=False, flags=flags, host_error_kms=None)
    model = composite_spectrum(wave, templates, best['rv_kms'], eta, ratio)
    residual = whiten_ar1((flux - model) / sigma, noise_rho)
    # Wide windows catch shifted host and contaminant lines. Continuum pixels
    # cannot dilute the line-only goodness diagnostic.
    mask = np.zeros(len(wave), bool)
    for template in templates:
        for center in template.centers_nm:
            mask |= np.abs(C_KMS * np.log(wave / center)) < 180.
    dof = residual.size - 2
    line_dof = int(np.sum(mask) * len(flux) - 2)
    q = float(np.sum(residual**2))
    qline = float(np.sum(residual[:,mask]**2))
    continuum = residual[:,~mask]
    # Adjacent unmasked pixels only; split pieces never get stitched together.
    adjacency = (~mask[:-1]) & (~mask[1:])
    a, b = residual[:,:-1][:,adjacency].ravel(), residual[:,1:][:,adjacency].ravel()
    correlation = float(np.corrcoef(a,b)[0,1]) if len(a)>3 and np.std(a)>1e-12 and np.std(b)>1e-12 else None
    if chi2.sf(q, dof) < .001 or chi2.sf(qline, line_dof) < .001:
        flags.append('spectral_residuals')
    if correlation is not None and abs(correlation) > .2:
        flags.append('correlated_noise')
    covariance = fit['covariance_kms2']
    errors = None if covariance is None else np.sqrt(np.diag(covariance)).tolist()
    if errors is not None and errors[1] > 10:
        flags.append('weak_neighbor_velocity')
    return dict(accepted=not flags, flags=flags, chi2=q, dof=dof,
                reduced_chi2=q/dof, line_chi2=qline, line_dof=line_dof,
                line_reduced_chi2=qline/line_dof, continuum_lag1=correlation,
                conditional_sigma_kms=errors)


def make_case(name, draw):
    if name not in SCENARIOS:
        raise ValueError('unknown scenario')
    # Paired seeds hold geometry/noise fixed across perturbation families.
    inputs = np.random.default_rng(53000 + draw)
    templates_rng = np.random.default_rng(61000 + draw)
    noise_rng = np.random.default_rng(71000 + draw)
    wave = np.arange(846., 870.001, .025)
    phase = 2*np.pi*np.arange(12)/12
    psi = phase + inputs.uniform(-.12,.12,len(phase))
    time_year = np.linspace(-2.5, 2.5, len(phase))
    dra, ddec, ratio = 300., 200., .4
    eta = np.column_stack((np.zeros(12), dra*np.sin(psi) + ddec*np.cos(psi)))
    ac = dra*np.cos(psi)-ddec*np.sin(psi)
    fit_eta = eta.copy()
    fit_ratio = ratio
    pair = (analytic_template(), analytic_template('line_rich'))
    if name == 'featureless_neighbor':
        pair = (pair[0], analytic_template('featureless_wd'))
    truth_pair = pair
    if name in ('template_mismatch','combined_mismatch'):
        truth_pair = tuple(perturbed_template(p, templates_rng) for p in pair)
    if name in ('geometry_flux_uncertainty','combined_mismatch'):
        # One external noisy sky-position measurement shared by every epoch.
        measured_delta = inputs.normal(0.,10.,2)
        fit_eta[:,1] += measured_delta[0]*np.sin(psi)+measured_delta[1]*np.cos(psi)
        fit_ratio *= np.exp(inputs.normal(0.,.25))
    throughput = np.ones((12,2))
    if name in ('window_losses','combined_mismatch'):
        throughput[:,0] = extraction_throughput(0.)
        throughput[:,1] = extraction_throughput(ac)
    slope = .5 if name in ('spectral_color','combined_mismatch') else 0.
    velocities = np.tile([12.,48.],(12,1))
    # Kinematic sinusoidal velocity histories; no mass/orbit inference is made.
    if name in ('host_orbit','combined_mismatch'):
        velocities[:,0] += 8*np.sin(2*np.pi*time_year/(400./365.25)+.4)
    if name in ('neighbor_orbit','combined_mismatch'):
        velocities[:,1] += 20*np.sin(2*np.pi*time_year/(1200./365.25)+1.2)
    rho = .7 if name in ('correlated_noise','combined_mismatch') else 0.
    model = time_variable_composite(wave,truth_pair,velocities,eta,ratio,throughput,slope)
    flux = model + ar1_noise(model.shape,.01,rho,noise_rng)
    return dict(wave=wave,flux=flux,model=model,templates=pair,truth_templates=truth_pair,
                velocities=velocities,eta=eta,fit_eta=fit_eta,fit_ratio=fit_ratio,
                throughput=throughput,time_year=time_year,psi_rad=psi,rho=rho,color_slope=slope)


def run_case(name, draw):
    case = make_case(name, draw)
    start = time.perf_counter()
    fit = fit_two_velocities(case['wave'],case['flux'],.01,case['templates'],case['fit_eta'],
                            case['fit_ratio'],starts=((0.,0.),(30.,60.),(-30.,60.),(30.,-30.)))
    assessment = assess_fit(case['wave'],case['flux'],.01,fit,case['templates'],case['fit_eta'],case['fit_ratio'])
    single = fit_single_velocity(case['wave'],case['flux'],.01,case['templates'][0],grid_size=41)
    reference = np.mean(case['velocities'],axis=0)
    best = fit['solutions'][0]['rv_kms'] if fit['solutions'] else None
    bias = None if best is None else (np.array(best)-reference).tolist()
    sig = assessment.get('conditional_sigma_kms')
    pulls = None if sig is None else (np.asarray(bias)/sig).tolist()
    single_bias = [r['rv_kms']-v for r,v in zip(single,case['velocities'][:,0]) if r['rv_kms'] is not None]
    record = dict(name=name,draw=draw,seed_inputs=53000+draw,seed_templates=61000+draw,seed_noise=71000+draw,
       fit=fit,assessment=assessment,reference_epoch_mean_kms=reference.tolist(),
       intrinsic_epoch_velocities_kms=case['velocities'].tolist(),bias_vs_epoch_mean_kms=bias,
       conditional_pull=pulls,single_epoch_rv=single,
       single_abs_bias_max_kms=float(max(np.abs(single_bias))) if single_bias else None,
       single_abs_bias_median_kms=float(np.median(np.abs(single_bias))) if single_bias else None,
       assumed_fit_ratio=case['fit_ratio'],true_rvs_ratio= .4,correlation_rho=case['rho'],
       spectral_color_slope=case['color_slope'],true_templates=[asdict(p) for p in case['truth_templates']],
       fit_templates=[asdict(p) for p in case['templates']],elapsed_seconds=time.perf_counter()-start)
    if name in ('correlated_noise','combined_mismatch'):
        correlated=fit_known_ar1(case['wave'],case['flux'],case['templates'],case['fit_eta'],case['fit_ratio'],case['rho'])
        correlated_assessment=assess_fit(case['wave'],case['flux'],.01,correlated,case['templates'],case['fit_eta'],case['fit_ratio'],case['rho'])
        corrected_bias=None if correlated['rv_kms'] is None else (np.asarray(correlated['rv_kms'])-reference).tolist()
        record['known_ar1_comparison']=dict(fit=correlated,assessment=correlated_assessment,
                bias_vs_epoch_mean_kms=corrected_bias,assumption='true injected rho=.7 supplied, not estimated')
    return record,case


def plot(out, records):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    style = Path(__file__).with_name('validation.mplstyle')
    with plt.style.context(str(style)):
        fig,axes=plt.subplots(2,1,figsize=(10,7.8),layout='constrained',sharex=True)
        for i,name in enumerate(SCENARIOS):
            for r in [r for r in records if r['name']==name]:
                x=i+.12*(r['draw']-1)
                bias=r['bias_vs_epoch_mean_kms']
                error=r['assessment'].get('conditional_sigma_kms')
                accepted=r['assessment']['accepted']
                if bias is not None:
                    axes[0].errorbar(x,bias[0],yerr=None if error is None else error[0],
                         fmt='o' if accepted else 'x',color='k' if accepted else '#b2182b',ms=6,capsize=3)
                axes[1].plot(x,r['single_abs_bias_max_kms'],'o',color='#2166ac',ms=5)
        axes[0].axhline(0,color='.5',lw=.8)
        axes[0].plot([],[],'ko',label='Pass diagnostic screen')
        axes[0].plot([],[],'x',color='#b2182b',label='Withhold pair RVs')
        axes[0].legend(loc='lower left',fontsize=11)
        axes[0].set_ylabel('Host RV error\n' + r'[km s$^{-1}$]',fontsize=14)
        axes[1].set_ylabel('Largest single-template RV error\n' + r'[km s$^{-1}$]',fontsize=14)
        axes[1].set_xticks(range(len(SCENARIOS)),LABELS,rotation=35,ha='right',fontsize=11)
        axes[1].set_xlim(-.5,9.5)
        for ext in ('png','pdf'):
            fig.savefig(out / ('rvs_robustness.'+ext),dpi=230)
        plt.close(fig)


def run(out,limit=None,repetitions=3):
    out=Path(out)
    out.mkdir(parents=True,exist_ok=False)
    records=[]
    for name in SCENARIOS[:limit]:
        for draw in range(repetitions):
            record,case=run_case(name,draw)
            records.append(record)
            (out/'records.json').write_text(json.dumps(records,indent=2)+'\n')
            if draw==0:
                np.savez_compressed(out/(name+'.npz'),**{k:case[k] for k in ('wave','flux','model',
                   'velocities','eta','fit_eta','throughput','time_year','psi_rad')})
            print(json.dumps(dict(name=name,draw=draw,status=record['fit']['status'],
                  flags=record['assessment']['flags'],bias=record['bias_vs_epoch_mean_kms'],
                  elapsed=record['elapsed_seconds'])),flush=True)
    plot(out,records)
    metadata=dict(scope='SIMULATION: analytic-spectrum stress tests, no real stellar templates or Gaia data',
      scenarios=list(SCENARIOS[:limit]),repetitions=repetitions,n_scans_per_case=12,n_wavelength_per_scan=961,
      wavelength_medium='vacuum; inherited illustrative centers, not atomic wavelength standards',
      response='R=11500 Gaussian; AC Gaussian sigma=120 mas extracted at +/-300 mas (assumed)',
      reference='Unweighted mean of 12 injected epoch velocities; varying cases have no true constant RV',
      uncertainty='Local fixed-template/geometry/ratio independent-sigma Gauss-Newton errors, not total errors',
      rejection='Withhold pair if non-ok rank/mode/bound status, chi-square p<0.001 globally or in +/-180 km/s line regions, |continuum lag1|>0.2, or secondary local error>10 km/s; uncalibrated screening',
      noise='Marginal normalized flux sigma=.01; AR1 rho=.7 in named cases; fitter assumes independence',
      perturbations='Depth log scatter .18; width log scatter .20; centers .4 km/s; external position measurement 10 mas per axis; log-ratio .25; color log slope .5 over 12 nm',
      velocities='Chosen kinematic sinusoids: host K8 km/s P400d; neighbor K20 km/s P1200d. No Kepler-consistent mass inference.',
      geometric_law='-0.146 km/s/mas from existing DR3 approximation; DR4 transfer unverified',
      seed_policy='Paired noise/input streams across scenarios; different repetition seeds; independent perturbation template stream',
      templates='No stellar spectral library found in this checkout data/; synthetic spectra only',
      code_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (Path(__file__),Path(__file__).with_name('rvs_blend.py'))})
    (out/'metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',required=True)
    parser.add_argument('--plot-only',action='store_true')
    parser.add_argument('--limit',type=int)
    parser.add_argument('--repetitions',type=int,default=3)
    args=parser.parse_args()
    if args.plot_only:
        output=Path(args.out)
        inputs=[output/'records.json',output/'metadata.json']+list(output.glob('*.npz'))
        hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs}
        plot(output,json.loads((output/'records.json').read_text()))
        assert hashes=={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs}
        (output/'plot_provenance.json').write_text(json.dumps(dict(operation='plot_only',
            input_sha256=hashes,code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),indent=2)+'\n')
    else:
        run(args.out,args.limit,args.repetitions)
