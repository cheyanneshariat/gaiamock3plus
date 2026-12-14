"""Reoptimized window profiles with fixed and uncertain independent calibration.

Two explicit difficult cases. No posterior coverage or global-mode claim.
"""
import os
os.environ['OMP_NUM_THREADS']='1'
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[key]='1'
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from gaiamock3plus import gaiamock as gm
from gaiamock3plus.sample_fit import independent_recovery as independent
from gaiamock3plus.sample_fit import empirical_lsf as empirical
from gaiamock3plus.sample_fit import calibrated_profile as calibrated
from gaiamock3plus.sample_fit.profile_uncertainty import profile_parameter

CASES=dict(circular=('independent_circular_g0_r0','ecc',np.array([0.,.04,.08,.12,.20,.30,.45])),
           partial=('independent_partial_g0_r0','P',np.array([500.,900.,1500.,2500.,4000.,6500.,10000.])))


def plot_result(payload,out):
    plt.style.use('sample_fit/validation.mplstyle')
    fig,axes=plt.subplots(1,2,figsize=(10,4.3),layout='constrained')
    fixed,free=payload['fixed_calibration'],payload['uncertain_calibration']
    for result,label,color,linestyle in [(fixed,'Fixed calibration','#2166ac','--'),(free,'Calibration profiled','k','-')]:
        if 'delta_objective' not in result: continue
        x=np.asarray(result['grid'])
        y=np.asarray(result['delta_objective'],float)
        axes[0].plot(x,y,'.'+linestyle,color=color,label=label,markersize=5)
        amp=(np.asarray(result['a0_mas']) if 'a0_mas' in result else
             np.array([node['fit']['a0_mas'] if node['success'] else np.nan for node in result['nodes']]))
        axes[1].plot(x,amp,'.'+linestyle,color=color,markersize=5)
    truth=payload['truth']['eccentricity' if payload['parameter']=='ecc' else 'P']
    for ax in axes:
        ax.axvline(truth,color='#b2182b',linestyle=':',linewidth=1.3)
        ax.set_xlabel(r'$e_{\rm inner}$' if payload['parameter']=='ecc' else r'$P_{\rm inner}$ [days]')
        if payload['parameter']=='P': ax.set_xscale('log')
    axes[0].set_yscale('symlog',linthresh=1)
    maxima=[np.nanmax(np.asarray(r['delta_objective'],float)) for r in (fixed,free) if 'delta_objective' in r]
    axes[0].set_ylim(-.08,max(5.,1.25*max(maxima)))
    axes[1].margins(y=.10)
    axes[0].set_ylabel(r'$\Delta(\chi^2+\mathrm{prior\ penalty})$')
    axes[0].axhline(1,color='.65',linestyle=':',linewidth=1)
    axes[0].axhline(3.84,color='.65',linestyle='--',linewidth=1)
    axes[0].legend(frameon=False,fontsize=10,loc='lower center',bbox_to_anchor=(.5,1.01),ncol=2)
    axes[1].plot(truth,payload['truth']['a0'],'*',color='#b2182b',markersize=12,label='Injected truth')
    axes[1].set_ylabel(r'$a_0$ [mas]')
    axes[1].legend(frameon=False,fontsize=10)
    for suffix in ('png','pdf'): fig.savefig(Path(out)/f"{payload['case']}_profile.{suffix}")
    plt.close(fig)


def run(out,windows,calibration_path,case,max_nfev):
    out=Path(out)
    out.mkdir(exist_ok=True)
    target,name,grid=CASES[case]
    result_path=out/(case+'.json.gz')
    if result_path.exists(): raise FileExistsError('Choose a new output directory or plot retained results')
    rows=[json.loads(l) for l in (Path(windows)/'results.jsonl').read_text().splitlines()]
    record=next(r for r in rows if r['case']['realization_id']==target)
    cf=gm.read_in_C_functions()
    cal=empirical.load_calibration(calibration_path)
    d,truth,aux=independent.make_scene(record['case'],cf)
    d['lsf_model']=cal['model']
    fit=independent.load_fit(Path(windows)/record['fit_file'])
    grid=np.unique(np.r_[grid,fit['p'][5 if name=='P' else 7]])
    started=time.monotonic()
    print(case,'fixed-calibration profile',flush=True)
    fixed=profile_parameter(fit,d,cf,name,grid,max_nfev=max_nfev)
    print(case,'all-mode calibration-nuisance profile',flush=True)
    uncertain=calibrated.profile_calibrated(fit,d,cf,cal,name,grid,max_nfev=max_nfev)
    result=dict(case=case,parameter=name,truth=truth,window_case=record['case'],fixed_calibration=fixed,
        uncertain_calibration=uncertain,elapsed_seconds=time.monotonic()-started,
        calibration_sha256=hashlib.sha256(Path(calibration_path).read_bytes()).hexdigest(),
        source_hashes={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in
            ['sample_fit/calibrated_profile.py','sample_fit/profile_uncertainty.py','sample_fit/empirical_lsf.py','sample_fit/uncertainty_examples.py','gaiamock_samples.py']},
        interpretation='SIMULATION. Reoptimized profiles in the searched mode. Calibration uses the independent Gaussian approximation. Dashed levels are likelihood-reference levels, not certified confidence coverage. Circular periastron degeneracy and partial-orbit aliases remain material.')
    with gzip.open(result_path,'wt') as f: json.dump(independent.jsonable(result),f,allow_nan=False)
    plot_result(result,out)
    (out/(case+'_caption.txt')).write_text(result['interpretation']+' The red line/star marks injected truth. Every other active target parameter is refitted at each grid node. The black curve also refits all shared calibration covariance modes with one Gaussian penalty. Each curve is referred to its own optimized minimum. Gaps retain failed nodes.\n')
    print(case,uncertain['status'],round(result['elapsed_seconds'],2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--windows',type=Path,required=True)
    p.add_argument('--calibration',type=Path,required=True)
    p.add_argument('--case',choices=CASES,required=True)
    p.add_argument('--max-nfev',type=int,default=100)
    a=p.parse_args()
    run(a.out,a.windows,a.calibration,a.case,a.max_nfev)
