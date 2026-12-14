"""Small independent clean-component RV comparison using saved window fits.

Data are simulated. RV errors/cadence are assumed, not inferred from magnitude.
"""
import os
os.environ['OMP_NUM_THREADS']='2'
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[key]='1'
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import sys
import time
import traceback
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
from astropy.timeseries import LombScargle
from gaiamock3plus import gaiamock as gm
from gaiamock3plus import gaiamock_samples as gs
from gaiamock3plus.sample_fit import joint_rv as jr
from gaiamock3plus.sample_fit import independent_recovery as independent
from gaiamock3plus.sample_fit import empirical_lsf as empirical
REF=dict(time_scale='TCB',reference_epoch_jd=2457936.875)


def design():
    rows=[]
    for scenario in ('nominal','weak_orbit','annual','partial','eccentric','circular','no_orbit'):
        for geometry in (0,2):
            rows.append(dict(id=f'{scenario}_g{geometry}',window_id=f'independent_{scenario}_g{geometry}_r0',
                n_rv=24,sigma_kms=.7,inner_mass_fraction=.4,inner_light_fraction=0.,trend=0.))
    rows.extend([dict(id='luminous_inner',window_id='independent_nominal_g1_r0',n_rv=24,sigma_kms=.7,
                     inner_mass_fraction=.4,inner_light_fraction=.15,trend=0.),
                 dict(id='sparse_RVs',window_id='independent_nominal_g0_r1',n_rv=8,sigma_kms=.7,
                     inner_mass_fraction=.4,inner_light_fraction=0.,trend=0.),
                 dict(id='outer_RV_trend',window_id='independent_nominal_g1_r1',n_rv=24,sigma_kms=.7,
                     inner_mass_fraction=.4,inner_light_fraction=0.,trend=.5)])
    rows.append(dict(id='photocenter_cancellation_alias',window_id='independent_weak_orbit_g1_r0',
        n_rv=24,sigma_kms=.7,inner_mass_fraction=.4,inner_light_fraction=0.,trend=0.))
    return rows


def make_rvs(case,d,truth,cf):
    rng=np.random.default_rng(np.random.SeedSequence([case['case_seed'],case['geometry'],1000]))
    t=np.sort(rng.choice(np.asarray(d['t']),size=min(case['n_rv'],len(d['t'])),replace=False))*365.25
    a0,node,w,inc=gm.get_Campbell_elements(truth['A'],truth['B'],truth['F'],truth['G']) if truth['a0'] else (0.,0.,0.,0.)
    total_mass=1.3
    a_relative_au=(total_mass*(truth['P']/365.25)**2)**(1/3)
    photocenter_fraction=truth['a0']/truth['plx']/a_relative_au
    if truth['a0']==0:
        B,beta,axis_ratio=0.,0.,1.
    elif 'weak_orbit' in case['id'] or case['id']=='photocenter_cancellation_alias':
        B=.4
        beta=B-photocenter_fraction
        axis_ratio=B/photocenter_fraction
    else:
        beta=case['inner_light_fraction']
        B=beta+photocenter_fraction
        axis_ratio=B/photocenter_fraction
    if not (0<=B<1 and 0<=beta<1):
        raise ValueError('chosen light/mass fractions cannot represent the photocenter orbit')
    a_primary_au=truth['a0']/truth['plx']*axis_ratio
    K=2*np.pi*a_primary_au*149597870.7*np.sin(inc)/(truth['P']*86400*np.sqrt(1-truth['eccentricity']**2))
    instrument=np.where(np.arange(len(t))%2==0,'A','B')
    zero=np.where(instrument=='A',12.,14.)
    noiseless=gm.predict_radial_velocities(t,truth['P'],truth['phi_p']*truth['P']/(2*np.pi),truth['eccentricity'],w,K,0.,cf)+zero+case['trend']*t/365.25
    rv=dict(t_day=t,rv_kms=noiseless+rng.normal(0,case['sigma_kms'],len(t)),sigma_kms=np.full(len(t),case['sigma_kms']),
        instrument=instrument,component='primary',source='simulation',contamination_status='clean',
        calibration_status='declared_simulation',velocity_frame='barycentric',**REF)
    return rv,dict(K_kms=float(K),w=float(w),gamma_kms={'A':12.,'B':14.},trend_kms_yr=case['trend'],
        inner_mass_fraction=B,inner_light_fraction=beta,primary_to_photocenter_axis_ratio=axis_ratio,
        total_mass_msun=total_mass if truth['a0'] else None,
        primary_mass_msun=(1-B)*total_mass if truth['a0'] else None,
        secondary_mass_msun=B*total_mass if truth['a0'] else None,
        relative_semimajor_au=a_relative_au if truth['a0'] else None,
        assumption='Kepler-consistent mass and light fractions; point photocenter; G fixes noise only, no stellar SED model; clean primary RVs')


def rv_starts(rv):
    t,y,sigma=(np.asarray(rv[k]) for k in ('t_day','rv_kms','sigma_kms'))
    y=y.copy()
    for label in np.unique(rv['instrument']):
        mask=rv['instrument']==label
        y[mask]-=np.mean(y[mask])
    frequency,power=LombScargle(t,y,sigma).autopower(minimum_frequency=1e-4,maximum_frequency=.1,samples_per_peak=12)
    periods=[]
    for index in np.argsort(power)[::-1]:
        p=1/frequency[index]
        if all(abs(p/old-1)>.05 for old in periods): periods.append(float(p))
        if len(periods)==5: break
    return [dict(P=p,phi_p=phase,ecc=.3,w=0.) for p in periods for phase in (0.,np.pi/2)]


def scalar_fit(fit,truth,rv_only=False):
    if fit is None: return dict(status='no_converged_fit')
    p=fit['parameters'] if rv_only else fit['p']
    period=p[0] if rv_only else p[5]
    return dict(status=fit['status'],P=float(period),sigma_P=float(fit['errors'][0 if rv_only else 5]),
        a0=None if rv_only else fit['a0_mas'],sigma_a0=None if rv_only else fit.get('sigma_a0_mas'),
        correct_period=bool(truth['a0']>0 and abs(period/truth['P']-1)<.05),
        flags=fit.get('flags',[]),rank=fit['covariance_diagnostics']['rank'],
        n_parameters=fit['covariance_diagnostics']['n_parameters'])


def run(directory,window_directory,calibration_path,limit=None):
    directory=Path(directory)
    directory.mkdir(exist_ok=True)
    window_directory=Path(window_directory)
    records={r['case']['realization_id']:r for r in [json.loads(l) for l in (window_directory/'results.jsonl').read_text().splitlines()]}
    calibration=empirical.load_calibration(calibration_path)
    sources={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in
        ['sample_fit/joint_rv.py','sample_fit/rv_experiment.py','sample_fit/independent_recovery.py','sample_fit/readiness_validation.py','sample_fit/empirical_lsf.py','gaiamock_samples.py']}
    config=dict(design=design(),sources=sources,window_design_sha256=hashlib.sha256((window_directory/'design.json').read_bytes()).hexdigest(),
        calibration_sha256=hashlib.sha256(Path(calibration_path).read_bytes()).hexdigest(),simulation_only=True,
        rv_noise='assumed 0.7km/s per epoch, independent, not a Gaia magnitude forecast',amplitude_mode='free_signed')
    cfgpath=directory/'design.json'
    if cfgpath.exists() and json.loads(cfgpath.read_text())!=config: raise ValueError('Changed experiment; use new output')
    cfgpath.write_text(json.dumps(config,indent=2)+'\n')
    ledger=directory/'results.jsonl'
    done={json.loads(l)['case']['id'] for l in ledger.read_text().splitlines()} if ledger.exists() else set()
    cf=gm.read_in_C_functions()
    attempted=0
    for case0 in design():
        if case0['id'] in done: continue
        if limit is not None and attempted>=limit: break
        if case0['window_id'] not in records: raise RuntimeError('Complete required independent window cases first')
        started=time.monotonic()
        base=records[case0['window_id']]
        case=dict(case0,case_seed=base['case']['seed'],geometry=base['case']['geometry'])
        row=dict(case=case,simulation_only=True)
        try:
            d,truth,aux=independent.make_scene(base['case'],cf)
            d['lsf_model']=calibration['model']
            wf=independent.load_fit(window_directory/base['fit_file'])
            rv,rvtruth=make_rvs(case,d,truth,cf)
            rf,ri=jr.fit_rv_only(rv,cf,time_reference=REF,starts=rv_starts(rv),max_nfev=350,outer_trend=case['trend']!=0)
            additional=[]
            wrong=wf['p'].copy()
            wrong[5]=max(10.01,min(9999.,wrong[5]/2))
            additional.append(wrong)
            if rf is not None:
                rp=rf['parameters']
                shifted=wf['p'].copy()
                shifted[5:8]=rp[:3]
                a,node,_,inc=gm.get_Campbell_elements(*wf['p'][8:12])
                shifted[8:12]=independent.rv.thiele_innes(a,node,inc,rp[3])
                additional.append(shifted)
            jf,ji=jr.fit_joint(wf,d,rv,cf,time_reference=REF,starts=additional,max_nfev=500,outer_trend=case['trend']!=0)
            row.update(truth=truth,rv_truth=rvtruth,window=scalar_fit(wf,truth),rv_only=scalar_fit(rf,truth,True),joint=scalar_fit(jf,truth),
                rv_candidates=ri['candidates'],joint_candidates=ji['candidates'])
            if jf is not None:
                calerror=empirical.propagate_calibration(jf,d,cf,calibration)
                row['joint_calibration']={k:v for k,v in calerror.items() if k.startswith('sigma_') or k in ('status','mode_conditional')}
                if 'covariance_total' in calerror:
                    index=list(calerror['free_indices']).index(5)
                    row['joint_calibration']['sigma_P_total']=float(np.sqrt(max(calerror['covariance_total'][index,index],0)))
                matrix=np.column_stack([np.asarray(rv['instrument'])==label for label in np.unique(rv['instrument'])]).astype(float)
                if case['trend']!=0: matrix=np.column_stack([matrix,rv['t_day']/365.25])
                beta=np.linalg.lstsq(matrix/rv['sigma_kms'][:,None],rv['rv_kms']/rv['sigma_kms'],rcond=None)[0]
                null_rv=float(np.sum(((rv['rv_kms']-matrix@beta)/rv['sigma_kms'])**2))
                row['diagnostic_delta_bic_joint']=float(base['null_objective']+null_rv-jf['objective']-8*np.log(d['counts'].size+len(rv['t_day'])))
                row['joint']['rv_parameters']=jf['rv_parameters']
                row['joint']['sigma_K_kms']=jf.get('sigma_K_kms')
                independent.save_fit(directory/(case['id']+'_joint.json.gz'),jf)
            row['status']='success' if jf is not None and rf is not None else 'fit_failure'
            payload=dict(rv=rv,rv_truth=rvtruth,window_case=base['case'],truth=truth,window_fit_file=str((window_directory/base['fit_file']).resolve()),rv_fit=rf)
            with gzip.open(directory/(case['id']+'_data.json.gz'),'wt') as handle:
                json.dump(independent.jsonable(payload),handle,allow_nan=False)
        except Exception as error:
            row.update(status='exception',error=repr(error),traceback=traceback.format_exc())
        row['elapsed_seconds']=time.monotonic()-started
        with ledger.open('a') as handle: handle.write(json.dumps(independent.jsonable(row),allow_nan=False)+'\n')
        print(case['id'],row['status'],round(row['elapsed_seconds'],2),flush=True)
        attempted+=1


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--windows',type=Path,required=True)
    parser.add_argument('--calibration',type=Path,required=True)
    parser.add_argument('--limit',type=int)
    args=parser.parse_args()
    run(args.out,args.windows,args.calibration,args.limit)
