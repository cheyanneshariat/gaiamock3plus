"""Bounded physical-scene challenges; simulations, never a production fitter.

The independent scene sum can contain several neighbors, variable neighbor light,
and two luminous inner components. The fitted baseline deliberately retains one
constant-flux neighbor and one point photocenter. WC2 and 2D checks use assumed
WC1 AL profiles and synthetic AC support. No real calibration claim follows.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback

os.environ['OMP_NUM_THREADS'] = '2'
for name in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[name] = '1'
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from scipy.optimize import least_squares
from gaiamock3plus import gaiamock as gm
from gaiamock3plus import gaiamock_samples as gs
from gaiamock3plus.sample_fit import readiness_validation as rv
from gaiamock3plus.sample_fit import outer_recovery_example as oe
from gaiamock3plus.sample_fit import keplerian_window as kw
from gaiamock3plus.sample_fit.empirical_lsf import load_calibration

VERSION = 'physical-boundaries-v2'
SCENARIOS = ('baseline', 'brighter_neighbor', 'two_neighbors', 'three_neighbors',
             'variable_neighbor', 'finite_same_color', 'finite_different_colors',
             'bright_2d_geometry', 'faint_wc2_geometry')


def scene_capability(name):
    unsupported = dict(two_neighbors='More than one neighbor is absent from the production sample model.',
                       three_neighbors='More than one neighbor is absent from the production sample model.',
                       variable_neighbor='The production sample model holds component flux ratio constant.',
                       finite_same_color='The production sample model represents the inner binary by one point.',
                       finite_different_colors='The production sample model has no separate inner-component colors.',
                       bright_2d_geometry='Native bright/gated 2D ingestion and real 2D response calibration are unavailable.',
                       faint_wc2_geometry='Native WC2 ingestion and a true WC2 LSF calibration are unavailable.')
    return dict(production_supported=name not in unsupported,
                limitation=unsupported.get(name, 'One-neighbor model geometry is supported; real calibration remains required.'))


def sum_scene_profiles(d, positions, fluxes, colors):
    """Independent nonnegative linear superposition of pixel-integrated profiles.

    positions contains (AL,AC) arrays per star, fluxes are relative to total
    inner light and may vary per transit. No fitted image model is used here.
    """
    answer = np.zeros_like(d['counts'], dtype=float)
    for (al, ac), flux, color in zip(positions, fluxes, colors):
        al = np.asarray(al)[:, None, None]
        profile = gs.gaia_profile(d['x'], al, color, d['fov'][:, None, None])
        if gs._is_2d(d):
            profile = profile[..., None, :] * gs.ac_profile(d['z'], np.asarray(ac)[:, None, None], color)[..., :, None]
        scale = np.asarray(flux)
        if scale.ndim:
            scale = scale.reshape((len(d['t']),) + (1,) * (answer.ndim - 1))
        answer += scale * profile
    return d['n_counts'] * answer + d['background']


def build_challenge(name, c_funcs):
    beta, mass_fraction = 0.2, 0.6 / 1.3
    relative_a = (1.3 * (400.0 / 365.25)**2)**(1/3) * 5
    a0 = (mass_fraction - beta) * relative_a
    case = dict(scenario=name, scene='background', geometry=0, seed=95101,
                independent_streams=True, period=400.0, a0=a0, rho=100.0, f=0.3,
                g_mag=15.0, dplx=-2.0, pmra_rel=2.0, pmdec_rel=-1.0)
    if name == 'brighter_neighbor':
        case['f'] = 3.0
    if name.startswith('finite_'):
        case['g_mag'] = 13.5
    if name == 'bright_2d_geometry':
        case.update(window='2d', g_mag=11.5)
    if name == 'faint_wc2_geometry':
        case['g_mag'] = 18.0
    d, truth, aux = rv.make_scene(case, c_funcs)
    # 2D is a geometry test with 32 transits spread over the full real scan span.
    # It keeps every CCD and every 2D pixel in those selected transits.
    if gs._is_2d(d):
        take = np.unique(np.linspace(0, len(d['t']) - 1, 32).round().astype(int))
        n = len(d['t'])
        d = {k: (v[take] if isinstance(v, np.ndarray) and v.ndim and len(v) == n else v) for k, v in d.items()}
        aux = dict(aux, inner_x=aux['inner_x'][take], inner_y=aux['inner_y'][take])
    t, psi, pf = d['t'], d['psi'], d['plx_factor']
    ix, iy = aux['inner_x'], aux['inner_y']
    dra, ddec = aux['true_neighbor_position_t0_mas']
    nb = dict(dra=dra, ddec=ddec, pmra_rel=2.0, pmdec_rel=-1.0, dplx=-2.0)
    astro = (0.0, 0.0, 5.0, 3.0, -4.0)
    ub, un = gs._positions(t, psi, pf, astro, ix, iy, nb)
    vb = vn = np.zeros_like(t)
    if gs._is_2d(d):
        vb, vn = gs._ac_positions(t, psi, d['plx_factor_ac'], astro, ix, iy, nb)
    positions, fluxes, colors = [(ub, vb), (un, vn)], [1.0, truth['f']], [1.48, 1.36]
    details = dict(n_neighbors=1, component_flux_ratio_constant=True, inner_point=True,
                   m1_msun=0.7, m2_msun=0.6, secondary_light_fraction=beta,
                   relative_inner_a_mas=relative_a,
                   inner_a0_definition='absolute G-light photocenter semimajor axis',
                   stellar_SED_consistency='colors, light fractions and magnitude are assumed independently of stellar atmospheres')
    if name in ('two_neighbors', 'three_neighbors'):
        for k, (ra, dec, f, color) in enumerate(((170.0, -115.0, 0.5, 1.60), (-180.0, 65.0, 0.25, 1.25))):
            if name == 'two_neighbors' and k == 1:
                continue
            extra = dict(dra=ra, ddec=dec, pmra_rel=-1.5, pmdec_rel=2.5, dplx=1.0)
            _, al = gs._positions(t, psi, pf, astro, ix, iy, extra)
            positions.append((al, np.zeros_like(al)))
            fluxes.append(f)
            colors.append(color)
        details['n_neighbors'] = len(positions) - 1
    if name == 'variable_neighbor':
        fluxes[1] = truth['f'] * (1 + 0.5 * np.sin(2 * np.pi * t * 365.25 / 270.0 + 0.3))
        details.update(component_flux_ratio_constant=False, fractional_flux_amplitude=0.5, variability_period_days=270.0,
                       flux_ratio_range=[float(np.min(fluxes[1])), float(np.max(fluxes[1]))])
    if name.startswith('finite_'):
        # photocenter = (beta-q)*relative; barycentric component separation obeys Kepler.
        relative_al = (ix * np.sin(psi) + iy * np.cos(psi)) / (beta - mass_fraction)
        common_al = ub - (ix * np.sin(psi) + iy * np.cos(psi))
        positions = [(common_al - mass_fraction * relative_al, vb),
                     (common_al + (1-mass_fraction) * relative_al, vb), (un, vn)]
        fluxes = [1-beta, beta, truth['f']]
        colors = ([1.48, 1.48, 1.36] if name == 'finite_same_color' else [1.40, 1.80, 1.36])
        details.update(inner_point=False, component_colors_per_um=colors[:2],
                       fitted_combined_color_per_um=1.48)
    mean = sum_scene_profiles(d, positions, fluxes, colors)
    rng = np.random.default_rng(np.random.SeedSequence([95101, 883]))
    d['counts'] = rng.poisson(mean) + gs.READ_NOISE * rng.normal(size=mean.shape)
    d['sigma'] = np.sqrt(mean + gs.READ_NOISE**2)
    truth.update(n_samples=int(d['counts'].shape[-1]), n_sample_values=int(d['counts'].size), **details)
    truth['experiment_type'] = 'SIMULATION; assumed response and photon budget'
    return d, truth, aux, mean


def image_only_exact(d, inner_start, outer_start, c_funcs, max_nfev):
    """Local identifiability diagnostic with every external residual removed.

    This bounded least-squares challenge is intentionally separate from the
    public exact fitter, whose mass priors remain mandatory.
    """
    p0 = kw.pack_parameters(inner_start, outer_start)
    active = np.array([gs.NAMES.index(k) for k in kw.DEFAULT_INNER_FREE] + list(range(kw.OFFSET, len(kw.NAMES))))
    lower, upper = np.full(len(p0), -np.inf), np.full(len(p0), np.inf)
    lower[2] = 1e-9
    lower[5], upper[5] = 10, 10000
    lower[7], upper[7] = 0, .99
    lower[kw.OFFSET], upper[kw.OFFSET] = 365.25, 1e6
    lower[kw.OFFSET+2], upper[kw.OFFSET+2] = 0, .99
    lower[kw.OFFSET+4], upper[kw.OFFSET+4] = 0, np.pi
    lower[kw.OFFSET+6] = 1e-9
    lower[kw.OFFSET+7], upper[kw.OFFSET+7] = 1e-8, 1-1e-8
    def unpack(q):
        p = p0.copy()
        p[active] = q
        return p
    def residual(q):
        model = kw._profile_photometry(unpack(q), d, c_funcs)['model']
        return ((d['counts']-model) / d['sigma']).ravel()
    opt = least_squares(residual, p0[active], bounds=(lower[active], upper[active]),
                        x_scale=kw.SCALE[active], diff_step=1e-6, max_nfev=max_nfev)
    p = unpack(opt.x)
    cov, diagnostic = gs._scaled_covariance(opt.jac)
    a0, grad, differentiable = kw._a0_gradient(p)
    var = grad[active] @ cov @ grad[active]
    return dict(p=p, names=list(kw.NAMES), success=bool(opt.success), nfev=opt.nfev,
                chi2=float(np.dot(opt.fun, opt.fun)), chi2_prior=0.0,
                a0_mas=a0, sigma_a0_mas=float(np.sqrt(max(var, 0))) if differentiable else None,
                outer=dict(zip(kw.OUTER_KEYS, p[kw.OFFSET:])),
                data_covariance_diagnostics=diagnostic,
                active_bounds={kw.NAMES[i]: int(b) for i,b in zip(active, opt.active_mask) if b},
                message=str(opt.message), n=int(d['counts'].size),
                flags=['independent_local_image_only_diagnostic', 'no_external_residuals',
                       'no_global_identifiability_or_coverage_claim'])


def simple_summary(fit, truth):
    return oe.jsonable(dict(success=fit['success'], scientific_status=fit.get('scientific_status'),
        n_samples=fit['n'], chi2_per_dof=fit.get('chi2_per_dof'),
        correct_period=abs(fit['p'][fit['names'].index('P')]/truth['P']-1)<0.05,
        optimizer_status=fit.get('optimizer_status'), message=fit.get('message'),
        P_days=fit['p'][fit['names'].index('P')],
        a0_mas=fit['a0_mas'], sigma_a0_mas=fit['sigma_a0_mas'],
        amplitude_error_mas=fit['a0_mas']-truth['a0'],
        chi2_per_sample=fit['chi2']/fit['n'], chi2=fit['chi2'], chi2_prior=fit.get('chi2_prior', 0),
        nfev=fit.get('nfev'), flags=fit.get('flags'), active_bounds=fit.get('active_bounds'),
        data_covariance_diagnostics=fit.get('data_covariance_diagnostics'),
        outer=fit.get('outer'), outer_errors=fit.get('outer_errors'),
        uncertainty_scope='local chosen mode; fixed LSF calibration; no global aliases or coverage'))


def record(out, row):
    with (out / 'attempts.jsonl').open('a') as stream:
        stream.write(rv.canonical_json(oe.jsonable(row))+'\n')
        stream.flush()
        os.fsync(stream.fileno())


def run(args):
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    calibration_path = Path(args.calibration).resolve()
    calibration = load_calibration(calibration_path)
    design = dict(version=VERSION, scenarios=list(SCENARIOS), exact_prior_modes=['nominal','all_external_10x','image_only'],
                  exact_start_factors=[0.7,1.5], max_nfev=args.max_nfev,
                  calibration_path=str(calibration_path), calibration_sha256=hashlib.sha256(calibration_path.read_bytes()).hexdigest(),
                  source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  shared_source_hashes=rv.source_fingerprint(),
                  fitter_settings=dict(n_candidates=1,n_rounds=1,period_range_days=[10.,10000.],window_photometry=True,fit_dplx=True),
                  scene_settings='fixed seed95101 geometry0; independent scan/orbit/prior/noise streams; challenge noise seed[95101,883]',
                  constraints='all attempted outcomes retained; one chosen constructed scene per physical challenge; shared calibration',
                  no_SOAR_holdout=True)
    manifest = out/'design.json'
    if manifest.exists() and json.loads(manifest.read_text()) != design:
        raise ValueError('Changed design/source; use fresh output directory')
    manifest.write_text(json.dumps(design, indent=2)+'\n')
    previous = [json.loads(x) for x in (out/'attempts.jsonl').read_text().splitlines()] if (out/'attempts.jsonl').exists() else []
    done = {r['identity'] for r in previous}
    cf = gm.read_in_C_functions()
    n_new = 0
    for name in SCENARIOS:
        identity = 'scene_'+name
        if identity in done:
            continue
        if args.limit is not None and n_new >= args.limit:
            return
        started = time.monotonic()
        row = dict(identity=identity, scenario=name, **scene_capability(name))
        try:
            d, truth, aux, mean = build_challenge(name, cf)
            d['lsf_model'] = calibration['model']
            fit, info = gs.search_samples(d, cf, prior=aux['prior'], n_candidates=1, n_rounds=1,
                period_range=(10.,10000.), window_photometry=True, fit_dplx=True, max_nfev=args.max_nfev)
            row.update(truth=truth, prior=aux['prior'], pixel_hashes=oe.array_hashes(d),
                       counts_shape=list(d['counts'].shape), scan_sha256=hashlib.sha256(np.c_[d['t'],d['psi'],d['plx_factor']].tobytes()).hexdigest(),
                       search_candidates=oe.candidate_statuses(info), delta_bic=info.get('delta_bic'),
                       no_orbit_status={k:info.get('no_orbit',{}).get(k) for k in ('success','optimizer_status','message','nfev','flags')},
                       status='numerical_failure' if fit is None or not fit['success'] else 'success')
            if fit is not None:
                row['fit'] = simple_summary(fit, truth)
                residual = (d['counts']-fit['model_counts'])/d['sigma']
                np.savez_compressed(out/(identity+'_compact.npz'),
                    residual_mean_over_ccd=np.mean(residual, axis=1),
                    true_mean_first_window=mean[0,0], fitted_mean_first_window=fit['model_counts'][0,0],
                    sample_al_first_window=d['x'][0,0], p=fit['p'], names=np.array(fit['names']))
        except Exception as error:
            row.update(status='exception', error=str(error), traceback=traceback.format_exc(limit=5))
        row['elapsed_seconds']=time.monotonic()-started
        record(out,row)
        n_new += 1
        print(identity,row['status'],round(row['elapsed_seconds'],2),flush=True)
    # Use exactly the already retained A1 scene seed and nominal noisy external data.
    case = oe.design()[0][0]
    d,truth,aux = rv.make_scene(case,cf)
    d['lsf_model']=calibration['model']
    measured=oe.external_measurements(case,truth,aux)
    old = ROOT.parent/'work/window_rv_20261103/exact_outer_v1'
    old_rows=[json.loads(x) for x in (old/'attempts.jsonl').read_text().splitlines()]
    seed_row=oe.best_attempt(old_rows,case['realization_id'],'quadratic')
    seed=oe.load_fit(old/seed_row['fit_file'])
    inner=dict(zip(seed['names'],seed['p']))
    hashes=oe.array_hashes(d)
    if hashes != seed_row['pixel_hashes']:
        raise ValueError('Exact prior study must use the original matched pixels')
    for mode in design['exact_prior_modes']:
        for factor in design['exact_start_factors']:
            identity=f'exact_{mode}_{factor}'
            if identity in done:
                continue
            if args.limit is not None and n_new >= args.limit:
                return
            started=time.monotonic()
            outer,projection=oe.start_outer(measured,factor)
            row=dict(identity=identity,scenario='exact_outer_prior_sensitivity',prior_mode=mode,start_factor=factor,
                     pixel_hashes=hashes,truth=truth,initial_support_projection=projection,
                     bound_hypothesis_assumed=True,external_measurements=measured)
            try:
                mult=10.0 if mode=='all_external_10x' else 1.0
                widen=lambda mapping: {k:(m,s*mult) for k,(m,s) in mapping.items()}
                if mode=='image_only':
                    fit=image_only_exact(d,inner,outer,cf,args.max_nfev)
                    row['actual_prior_terms']=0
                else:
                    prior=widen(aux['prior'])
                    geometry=widen(measured['outer_priors'])
                    mass=(measured['total_mass_prior'][0],measured['total_mass_prior'][1]*mult)
                    fraction=(measured['mass_fraction_prior'][0],measured['mass_fraction_prior'][1]*mult)
                    fit=kw.fit_keplerian_windows(d,inner,cf,outer,prior=prior,outer_priors=geometry,
                        total_mass_prior=mass,mass_fraction_prior=fraction,free_outer=kw.OUTER_KEYS,
                        window_photometry=True,max_nfev=args.max_nfev,period_bounds=(10.,10000.),outer_period_bounds=(365.25,1e6))
                    row['priors_used']=dict(imaging=prior,outer=geometry,total_mass=mass,mass_fraction=fraction)
                row.update(status='success' if fit['success'] else 'numerical_failure',fit=simple_summary(fit,truth))
                np.savez_compressed(out/(identity+'_compact.npz'),p=fit['p'],names=np.array(fit['names']))
            except Exception as error:
                row.update(status='exception',error=str(error),traceback=traceback.format_exc(limit=5))
            row['elapsed_seconds']=time.monotonic()-started
            record(out,row)
            n_new+=1
            print(identity,row['status'],round(row['elapsed_seconds'],2),flush=True)


def plot(out):
    import matplotlib.pyplot as plt
    plt.style.use(Path(__file__).with_name('validation.mplstyle'))
    rows=[json.loads(x) for x in (out/'attempts.jsonl').read_text().splitlines()]
    scene=[r for r in rows if r['identity'].startswith('scene_') and 'fit' in r]
    fig,axes=plt.subplots(1,2,figsize=(13,5.5),layout='constrained')
    labels=['Baseline','Bright neighbor','2 neighbors','3 neighbors','Variable light','Same color','Two colors','2D geometry','WC2 geometry']
    for i,r in enumerate(scene):
        fit=r['fit']
        axes[0].plot(i,fit['amplitude_error_mas'],marker='o',color='k',ms=5)
        axes[1].plot(i,fit['chi2_per_sample'],marker='o',color='k',ms=5)
    for ax in axes:
        ax.set_xticks(range(len(scene)),[labels[SCENARIOS.index(r['scenario'])] for r in scene],rotation=45,ha='right')
    axes[0].axhline(0,color='#bd2b2b',ls='--',lw=1)
    axes[0].set_yscale('symlog',linthresh=0.1)
    axes[0].set_ylim(-0.1,45)
    axes[0].set_yticks([-0.1,0,0.1,1,10,30],['-0.1','0','0.1','1','10','30'])
    axes[0].set_ylabel(r'$a_{0,\mathrm{fit}}-a_{0,\mathrm{true}}$ [mas]')
    axes[1].axhline(1,color='#bd2b2b',ls='--',lw=1)
    axes[1].set_yscale('log')
    axes[1].set_ylabel(r'Image $\chi^2$/sample')
    for ext in ('png','pdf'):
        fig.savefig(out/f'physical_challenges.{ext}',dpi=250)
    plt.close(fig)
    exact=[r for r in rows if r['identity'].startswith('exact_') and 'fit' in r]
    fig,axes=plt.subplots(1,2,figsize=(10,4.8),layout='constrained')
    modes=('nominal','all_external_10x','image_only')
    for r in exact:
        x=modes.index(r['prior_mode'])+(-.06 if r['start_factor']==.7 else .06)
        marker='o' if r['status']=='success' else 'x'
        axes[0].plot(x,r['fit']['a0_mas'],marker=marker,color='k',ms=6)
        axes[1].plot(x,r['fit']['outer']['period']/365.25,marker=marker,color='k',ms=6)
    for ax in axes:
        ax.set_xticks(range(3),['Nominal','10x weaker','Image only'],rotation=15)
    axes[0].set_ylabel(r'Inner $a_0$ [mas]')
    axes[1].set_ylabel(r'Outer period [yr]')
    if exact:
        axes[0].axhline(exact[0]['truth']['a0'],color='#bd2b2b',ls='--')
        axes[1].axhline(exact[0]['truth']['p_outer_days']/365.25,color='#bd2b2b',ls='--')
    for ext in ('png','pdf'):
        fig.savefig(out/f'exact_prior_sensitivity.{ext}',dpi=250)
    plt.close(fig)
    (out/'figures.caption.txt').write_text('SIMULATION. Physical challenges fit one constant-flux neighbor and one point inner photocenter. The amplitude-error axis is linear between -0.1 and +0.1 mas and logarithmic outside. Same-color and two-color labels refer to finite luminous inner components. Points show best local estimates. No uncertainty coverage is implied. The WC2 and 2D cases use assumed WC1 along-scan response and a separable synthetic across-scan profile. Exact-outer points retain both starts. Crosses denote optimizer failure; dashed red lines mark truth. External priors are all widened together in the middle comparison. Image-only removes every external residual in an independent local diagnostic. All fits keep calibration fixed.\n')


def main():
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('action',choices=('run','plot'))
    parser.add_argument('--out',required=True)
    parser.add_argument('--calibration',default=str(ROOT.parent/'work/window_release_20261102/calibration_v2/calibration.npz'))
    parser.add_argument('--max-nfev',type=int,default=350)
    parser.add_argument('--limit',type=int)
    args=parser.parse_args()
    if args.action=='run':
        run(args)
    else:
        plot(Path(args.out))
if __name__=='__main__':
    main()
