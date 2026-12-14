"""Plot every attempted independent-window recovery; no new fits."""
from pathlib import Path
import json
import numpy as np
import matplotlib.pyplot as plt

ORDER=['nominal','weak_prior','offset_prior','circular','eccentric','annual','partial','weak_orbit','no_neighbor']
LABELS=['Nominal','Weak imaging prior','Offset imaging prior','Circular','Eccentric (e=0.8)','Annual + background','Partial orbit (4000 d)','Weak orbit (0.2 mas)','No neighbor']


def plot(directory,output):
    directory,output=Path(directory),Path(output)
    output.mkdir(exist_ok=True)
    rows=[json.loads(l) for l in (directory/'results.jsonl').read_text().splitlines()]
    plt.style.use('sample_fit/validation.mplstyle')
    fig,axes=plt.subplots(1,2,figsize=(11,6.5),sharey=True,layout='constrained',gridspec_kw=dict(width_ratios=[1,1.5]))
    for i,name in enumerate(ORDER):
        group=[r for r in rows if r['case']['scenario']==name]
        recovered=sum(r.get('status')=='success' and r.get('correct_period') and r.get('detected_orbit') for r in group)
        axes[0].barh(i,recovered,height=.58,color='#2166ac')
        axes[0].text(recovered+.15,i,f'{recovered}/8',va='center',fontsize=11)
        for j,r in enumerate(group):
            z=r.get('z',{}).get('a0')
            if z is None: continue
            right=r.get('correct_period',False)
            axes[1].plot(z,i+(j-3.5)*.065,'o',ms=4.5,mec='k',mfc='k' if right else 'white')
    axes[0].set_xlim(0,9.5)
    axes[0].set_xticks([0,2,4,6,8])
    axes[0].set_yticks(range(len(ORDER)),LABELS,fontsize=12)
    axes[0].invert_yaxis()
    axes[0].set_xlabel('Recovered inner orbits')
    axes[1].axvspan(-1,1,color='.92',zorder=-2)
    for x in (-3,3): axes[1].axvline(x,color='.6',ls=':',lw=1)
    axes[1].axvline(0,color='.6',lw=.8)
    axes[1].set_xscale('symlog',linthresh=3)
    axes[1].set_xlabel(r'$(a_{0,\mathrm{fit}}-a_{0,\mathrm{true}})/\sigma_{a_0}$')
    axes[1].plot([],[],'ko',ms=5,label='Period within 5%')
    axes[1].plot([],[],'o',mec='k',mfc='white',ms=5,label='Other period')
    axes[1].legend(frameon=False,fontsize=10,loc='lower center',bbox_to_anchor=(.5,1.01),ncol=2)
    axes[0].tick_params(axis='y',pad=8)
    for ext in ('png','pdf'): fig.savefig(output/f'independent_recovery.{ext}')
    caption=('SIMULATION. Eight independent target draws per scenario: two realizations at each of four fixed scan histories. '
      'Separate random streams generate scan selection, physical angles, imaging priors and noise. All targets share one independent simulated-star LSF calibration. '
      'Recovery requires numerical success, period within 5% and diagnostic delta BIC > 10. Filled/open points distinguish correct/other periods. '
      'Horizontal gray band gives plus/minus 1 reported local total amplitude error; dotted lines mark plus/minus 3. '
      'The apparent vertical spread separates individual draws and has no physical meaning. Local errors include calibration transfer where available. '
      'Missing amplitude errors are omitted from the scatter but retained in the ledger and recovery denominator. '
      'The no-inner-orbit controls are reported separately in summary.json. These small constructed examples do not establish population completeness or global uncertainty coverage.\n')
    (output/'independent_recovery.caption.txt').write_text(caption)
    return fig


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    plot(a.results,a.out)
