"""Independent target/calibration noise ensemble with complete failure counts.

Calibration measurements follow an explicitly assumed local Gaussian law.
This checks local uncertainty propagation in that experiment, not real Gaia
calibration coverage. The target-generating profile is fixed independently of
each measured calibration. No injected orbit is used to start the search.
"""
import argparse
import hashlib
import json
from pathlib import Path
import time
import traceback

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import binomtest

from gaiamock3plus import gaiamock as gm
from gaiamock3plus import gaiamock_samples as gs
from gaiamock3plus.sample_fit import empirical_lsf as el
from gaiamock3plus.sample_fit import independent_recovery as ir
from gaiamock3plus.sample_fit import readiness_validation as rv

SKY = [(150.,20.), (210.,-35.), (45.,60.), (300.,-60.)]
GROUPS = [('nominal',24,{}), ('weak',24,{'a0':.2}),
          ('annual',16,{'period':365.25,'dplx':-4.,'rho':200.,'f':.15}),
          ('eccentric',16,{'ecc':.8}), ('circular',16,{'ecc':0.}),
          ('partial',8,{'period':4000.}), ('null',24,{'a0':0.})]
SETTINGS = dict(n_candidates=3,n_rounds=2,period_range=(10.,10000.),max_nfev=600)


def design():
    rows = []
    for j,(name,count,extra) in enumerate(GROUPS):
        for i in range(count):
            case = dict(scene='synthetic_linear_light_contamination',scenario=name,
                g_mag=15.,a0=1.5,period=400.,ecc=.3,rho=100.,f=.3,
                geometry=i%4,sky_position=SKY[i%4],seed=930000+100*j+i,
                independent_streams=True,realization_id=f'{name}_{i:03d}')
            case.update(extra)
            rows.append(case)
    return rows


def draw_calibration(center, seed):
    rng = np.random.default_rng(np.random.SeedSequence([seed,40291]))
    q = rng.multivariate_normal(center['parameters'],center['covariance'],check_valid='raise')
    n = 2*len(center['nu_grid'])*len(el.CENTERS_MAS)
    model = el._table_from_parameters(center['nu_grid'],q[:n].reshape(2,len(center['nu_grid']),-1),q[n:n+2])
    identifier = hashlib.sha256(q.tobytes()).hexdigest()
    model['calibration_id'] = identifier
    metadata = dict(center['metadata'],data_sha256=identifier,
        provenance={'kind':'SIMULATION','method':'local Gaussian independent calibration measurement'})
    return dict(center,model=model,parameters=q,metadata=metadata)


def generate(case, center, cf):
    d,truth,aux = ir.make_scene(case,cf)
    # Make the true instrument profile exactly the declared central calibration.
    # Its measured realization is drawn separately and never generates counts.
    td = dict(d,lsf_model=center['model'])
    dra,ddec = aux['true_neighbor_position_t0_mas']
    pars = np.zeros(len(gs.NAMES))
    vals = dict(ra=0.,dec=0.,plx=truth['plx'],pmra=3.,pmdec=-4.,P=truth['P'],
        phi_p=truth['phi_p'],ecc=truth['eccentricity'],A=truth['A'],B=truth['B'],
        F=truth['F'],G=truth['G'],dra=dra,ddec=ddec,pmra_rel=2.,pmdec_rel=-1.,
        dplx=truth['dplx'],log10_f=np.log10(truth['f']),log10_N=np.log10(d['n_counts']),
        background=float(d['background']))
    for key,value in vals.items():
        pars[gs.NAMES.index(key)] = value
    mean = gs.model_counts(pars,td,cf)
    rng = np.random.default_rng(np.random.SeedSequence([case['seed'],998321]))
    d['counts'] = rng.poisson(mean)+gs.READ_NOISE*rng.normal(size=mean.shape)
    d['sigma'] = np.sqrt(mean+gs.READ_NOISE**2)
    truth['lsf_truth'] = 'fixed central independently measured calibration table'
    return d,truth,aux


def proportions(success,total):
    if total == 0:
        return dict(numerator=success,denominator=total,value=None,ci95=None)
    ci = binomtest(success,total).proportion_ci(confidence_level=.95,method='exact')
    return dict(numerator=success,denominator=total,value=success/total,ci95=[ci.low,ci.high])


def coverage(rows,parameter,level):
    key = 'z_'+parameter
    available = [r for r in rows if r.get('success') and r.get('correct_period') and r.get(key) is not None]
    hit = sum(abs(r[key]) <= level for r in available)
    return dict(conditional_on_correct_period_and_available=proportions(hit,len(available)),
                all_attempts=proportions(hit,len(rows)),unavailable_or_wrong=len(rows)-len(available))


def summarize(rows):
    output = dict(planned_attempts=len(design()),recorded_attempts=len(rows),groups={},
        interpretation='Gaussian calibration-measurement ensemble; fixed known noise; local selected-mode errors; no real-data coverage claim')
    for name,_,_ in GROUPS:
        group = [r for r in rows if r['case']['scenario'] == name]
        item = dict(attempted=len(group),numeric_success=sum(r.get('success',False) for r in group),
            correct_period=sum(r.get('success',False) and r.get('correct_period',False) for r in group),
            detections=sum(r.get('detected',False) for r in group),
            numerical_failures=sum(not r.get('success',False) for r in group),
            coverage={f'{param}_{level}sigma':coverage(group,param,level) for param in ('P','a0') for level in (1,1.96)})
        if name == 'null':
            item['false_detection_fraction'] = proportions(item['detections'],len(group))
        output['groups'][name] = item
    return output


def plot(rows,out):
    summary = summarize(rows)
    names = [x[0] for x in GROUPS]
    with plt.rc_context({'font.family':'serif','mathtext.fontset':'cm','font.size':11,
        'axes.labelsize':13,'xtick.direction':'in','ytick.direction':'in','xtick.top':True,
        'ytick.right':True,'legend.frameon':False,'pdf.fonttype':42}):
        fig,axes = plt.subplots(1,2,figsize=(11,4.8),layout='constrained')
        for i,name in enumerate(names):
            item = summary['groups'][name]
            axes[0].bar(i-.15,item['correct_period'],width=.28,color='#2166ac',label='Correct period' if i == 0 else None)
            axes[0].bar(i+.15,item['detections'],width=.28,color='#267a64',label=r'$\Delta$BIC > 10' if i == 0 else None)
            axes[0].text(i,item['attempted']+.4,str(item['attempted']),ha='center',fontsize=9)
        axes[0].set_xticks(range(len(names)),names,rotation=35,ha='right')
        axes[0].set_ylabel('Number of realizations')
        axes[0].set_ylim(0,34)
        axes[0].legend(loc='upper right',fontsize=9)
        regular = names[:-2]
        for j,param in enumerate(('a0','P')):
            for i,name in enumerate(regular):
                item = summary['groups'][name]['coverage'][f'{param}_1sigma']['conditional_on_correct_period_and_available']
                if item['value'] is None:
                    continue
                y = item['value']
                lo,hi = item['ci95']
                axes[1].errorbar(i+(j-.5)*.18,y,[[y-lo],[hi-y]],fmt='os'[j],
                    color=('#2166ac','#c87522')[j],capsize=2,label=(r'$a_0$' if j == 0 else 'Period') if i == 0 else None)
        axes[1].axhline(.682689,color='0.5',ls='--',lw=1)
        axes[1].set_xticks(range(len(regular)),regular,rotation=35,ha='right')
        axes[1].set(ylabel=r'Fraction within reported $1\sigma$',ylim=(0,1.06))
        axes[1].legend(loc='lower left',fontsize=9)
        for ext in ('png','pdf'):
            fig.savefig(out/('coverage_summary.'+ext),dpi=230)
        plt.close(fig)
    (out/'coverage_summary.caption.txt').write_text(
        'SIMULATION. Left: correct periods are within 5% of the injected value; green bars use the diagnostic detection score. '
        'Numbers above each group give attempted realizations. Null cases have no true orbital period. '
        'Right: one-standard-deviation containment among correct-period fits with an available total local uncertainty. '
        'Bars are exact 95% binomial intervals, not orbital errors. The dashed line is the Gaussian expectation. '
        'The summary ledger retains every failed, wrong-period and unavailable-error case. '
        'Independent Gaussian draws perturb all shared calibration modes; the true instrument table stays fixed. '
        'The experiment assumes this local calibration law and independent known sample noise.\n')


def run(out,calibration,limit=None):
    out = Path(out)
    out.mkdir(parents=True,exist_ok=True)
    center = el.load_calibration(calibration)
    cfg = dict(cases=design(),settings=SETTINGS,
        sources=rv.source_fingerprint(),this_source=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        calibration_sha256=hashlib.sha256(Path(calibration).read_bytes()).hexdigest(),
        calibration_noise='independent multivariate Gaussian draws from saved 62-mode covariance, around fixed true center')
    cfg = ir.jsonable(cfg)
    path = out/'design.json'
    if path.exists() and json.loads(path.read_text()) != cfg:
        raise ValueError('code or design changed; use a new output folder')
    path.write_text(json.dumps(cfg,indent=2)+'\n')
    ledger = out/'results.jsonl'
    rows = [json.loads(line) for line in ledger.read_text().splitlines()] if ledger.exists() else []
    done = {row['case']['realization_id'] for row in rows}
    cf = gm.read_in_C_functions()
    attempted = 0
    for case in cfg['cases']:
        if case['realization_id'] in done:
            continue
        if limit is not None and attempted >= limit:
            break
        start = time.monotonic()
        row = dict(case=case,simulation_only=True)
        try:
            d,truth,aux = generate(case,center,cf)
            measured = draw_calibration(center,case['seed'])
            d['lsf_model'] = measured['model']
            fit,info = gs.search_samples(d,cf,prior=aux['prior'],fit_dplx=True,
                window_photometry=True,period_range=SETTINGS['period_range'],
                n_candidates=SETTINGS['n_candidates'],n_rounds=SETTINGS['n_rounds'],max_nfev=SETTINGS['max_nfev'])
            row.update(truth=truth,scan_sha256=aux['scan_sha256'],
                calibration_parameters=measured['parameters'].tolist(),
                success=bool(fit is not None and fit.get('success') and info.get('no_orbit',{}).get('success')),
                search_status=info.get('status'),delta_bic=info.get('delta_bic'))
            if fit is not None:
                prop = el.propagate_calibration(fit,d,cf,measured) if truth['a0'] > 0 else {'status':'null_amplitude_boundary'}
                if prop.get('status') == 'local_linear_independent_calibration':
                    p_index = list(prop['free_indices']).index(gs.NAMES.index('P'))
                    prop['sigma_P_total'] = float(np.sqrt(prop['covariance_total'][p_index,p_index]))
                prop = {key:value for key,value in prop.items() if not key.startswith('covariance_') and key != 'free_indices'}
                period = float(fit['p'][5])
                row.update(P=period,a0=fit['a0_mas'],correct_period=truth['a0'] > 0 and abs(period/truth['P']-1)<.05,
                    detected=row['success'] and info['delta_bic']>10,fit_flags=fit.get('flags'),
                    covariance=fit.get('covariance_diagnostics'),calibration=prop,
                    alternatives=[dict(start_P=s,P=f['p'][5],objective=f['chi2']+f.get('chi2_prior',0),success=f.get('success')) for s,f in info['candidates']],
                    chi2_per_dof=fit.get('chi2_per_dof'))
                for param,estimate,skey in [('P',period,'sigma_P_total'),('a0',fit['a0_mas'],'sigma_a0_total')]:
                    sigma = prop.get(skey)
                    row['sigma_'+param] = sigma
                    row['z_'+param] = (estimate-truth[param])/sigma if sigma is not None and np.isfinite(sigma) and sigma>0 else None
                ir.save_fit(out/(case['realization_id']+'.json.gz'),fit)
            else:
                row.update(correct_period=False,detected=False)
        except Exception as error:
            row.update(success=False,status='exception',error=repr(error),traceback=traceback.format_exc())
        row['elapsed_seconds'] = time.monotonic()-start
        row = ir.jsonable(row)
        with ledger.open('a') as handle:
            handle.write(json.dumps(row,allow_nan=False)+'\n')
        rows.append(row)
        attempted += 1
        print(case['realization_id'],row.get('success'),row.get('correct_period'),round(row['elapsed_seconds'],2),flush=True)
    (out/'summary.json').write_text(json.dumps(ir.jsonable(summarize(rows)),indent=2)+'\n')
    plot(rows,out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',required=True)
    parser.add_argument('--calibration',default='examples/isolated_star_calibration_simulation_v1.npz')
    parser.add_argument('--limit',type=int)
    args = parser.parse_args()
    run(args.out,args.calibration,args.limit)
