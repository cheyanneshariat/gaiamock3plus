"""Bounded independent-stream window recovery study, four scan geometries.

Run with a new output directory. Resume requires identical code and settings.
No interpretation as population completeness or a calibrated false-positive rate.
"""
import os
os.environ['OMP_NUM_THREADS']='2'
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):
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
from gaiamock3plus import gaiamock as gm
from gaiamock3plus.sample_fit import readiness_validation as rv

SKY=[(150.,20.),(210.,-35.),(45.,60.),(300.,-60.)]


def design():
    scenarios=[dict(scenario='nominal'),dict(scenario='weak_prior'),dict(scenario='offset_prior'),
        dict(scenario='circular',ecc=0.),dict(scenario='eccentric',ecc=.8),
        dict(scenario='annual',period=365.25,dplx=-4.,rho=200.,f=.15,pmra_rel=12.,pmdec_rel=-7.),
        dict(scenario='partial',period=4000.),dict(scenario='weak_orbit',a0=.2),
        dict(scenario='no_orbit',a0=0.),dict(scenario='no_neighbor',f=0.)]
    rows=[]
    for i,overrides in enumerate(scenarios):
        for geometry,position in enumerate(SKY):
            for realization in range(2):
                case=dict(scene='synthetic_linear_light_contamination',g_mag=15.,a0=1.5,period=400.,
                    ecc=.3,rho=100.,f=.3,geometry=geometry,sky_position=list(position),
                    seed=82000+100*i+realization,independent_streams=True)
                case.update(overrides)
                case['realization_id']=f"independent_{case['scenario']}_g{geometry}_r{realization}"
                rows.append(case)
    return rows


def make_scene(case,cf):
    data,truth,aux=rv.make_scene(case,cf)
    rng=np.random.default_rng(np.random.SeedSequence([case['seed'],case['geometry'],900]))
    if case['scenario']=='weak_prior':
        # Replace with independently drawn, explicitly broader measurements.
        for key,exact in zip(('dra','ddec'),aux['true_neighbor_position_t0_mas']):
            aux['prior'][key]=(float(exact+50*rng.normal()),50.)
        aux['prior']['log10_f']=(float(np.log10(truth['f'])+.5*rng.normal()),.5)
    if case['scenario']=='offset_prior':
        aux['prior']['dra']=(aux['prior']['dra'][0]+15.,5.)
        aux['prior']['log10_f']=(aux['prior']['log10_f'][0]+np.log10(1.4),.2/np.log(10))
        truth['prior_misspecification']='+15mas RA and factor1.4 flux offsets added to noisy prior'
    data['ra0'],data['dec0']=case['sky_position']
    return data,truth,aux


def jsonable(value):
    if isinstance(value,np.ndarray): return jsonable(value.tolist())
    if isinstance(value,dict): return {k:jsonable(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)): return [jsonable(v) for v in value]
    return rv.finite_json(value)


def save_fit(path,fit):
    excluded={'model_counts','window_photometry_covariance','window_photometry_conditional_covariance'}
    with gzip.open(path,'wt') as out:
        json.dump(jsonable({k:v for k,v in fit.items() if k not in excluded}),out,allow_nan=False)


def load_fit(path):
    with gzip.open(path,'rt') as inp: fit=json.load(inp)
    for key in ('p','errors','covariance','free_indices','window_counts','window_background'):
        if key in fit: fit[key]=np.asarray(fit[key],dtype=int if key=='free_indices' else float)
    return fit


def run(out,calibration,limit=None):
    out=Path(out)
    out.mkdir(exist_ok=True)
    settings=dict(n_candidates=2,n_rounds=2,period_range=[10.,1e4],max_nfev=600,
        window_photometry=True,propagate_calibration=True)
    sources=rv.source_fingerprint()
    sources['sample_fit/independent_recovery.py']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    cfg=dict(design=design(),settings=settings,source_hashes=sources,
        calibration_sha256=hashlib.sha256(Path(calibration).read_bytes()).hexdigest(),
        planned_attempts=80,simulation_only=True,
        limitations=['Constructed conditional scenarios; no completeness inference.',
            'Shared calibration across targets; coverage estimates remain conditional.',
            'Offset-prior case deliberately violates its assumed Gaussian prior.'])
    path=out/'design.json'
    if path.exists():
        if json.loads(path.read_text())!=cfg: raise ValueError('source or configuration changed; use a new output directory')
    else: path.write_text(json.dumps(cfg,indent=2)+'\n')
    ledger=out/'results.jsonl'
    rows=[json.loads(s) for s in ledger.read_text().splitlines()] if ledger.exists() else []
    done={r['case']['realization_id'] for r in rows}
    cf=gm.read_in_C_functions()
    attempted=0
    for case in cfg['design']:
        if case['realization_id'] in done: continue
        if limit is not None and attempted>=limit: break
        started=time.monotonic()
        row=dict(case=case,simulation_only=True)
        try:
            d,truth,aux=make_scene(case,cf)
            result,fit,fd=rv.fit_scene(d,truth,aux,'calibrated',cf,settings,str(calibration))
            row.update(result,truth=truth,prior=aux['prior'],n_transits=len(d['t']),scan_sha256=aux['scan_sha256'])
            if fit is not None:
                fit_path=out/(case['realization_id']+'.json.gz')
                save_fit(fit_path,fit)
                row['fit_file']=fit_path.name
        except Exception as error:
            row.update(status='exception',error=repr(error),traceback=traceback.format_exc())
        row['elapsed_seconds']=time.monotonic()-started
        with ledger.open('a') as f: f.write(json.dumps(jsonable(row),allow_nan=False)+'\n')
        print(case['realization_id'],row['status'],row.get('correct_period'),round(row['elapsed_seconds'],2),flush=True)
        attempted+=1


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--calibration',type=Path,required=True)
    parser.add_argument('--limit',type=int)
    args=parser.parse_args()
    run(args.out,args.calibration,args.limit)
