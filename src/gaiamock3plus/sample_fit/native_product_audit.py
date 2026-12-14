"""Read-only native-product readiness audit with exact, bounded local inputs.

An epoch-astrometry XML is recorded as astrometry only. It cannot validate the
image reader. Contract checks use an explicitly synthetic draft-schema fixture.
Official ESA pages are saved verbatim with hashes. No large products are fetched.
"""
import argparse
import hashlib
from html.parser import HTMLParser
import json
import io
import zipfile
from pathlib import Path
import sys
import subprocess
import urllib.request
import urllib.parse
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
from astropy.io.votable import parse
from gaiamock3plus import dr4_epoch_image as native

LOCAL_ASTROMETRY=Path('data/GAIA_DR4_PRERELEASE_EPOCH_ASTROMETRY_RAW.xml')
LOCAL_DRAFT=Path('data/gaia-dr4-prerelease-draft-data-model.pdf')
LOCAL_TEXT=LOCAL_DRAFT.with_name('datamodel.txt')
PAGES={'dr4':'https://www.cosmos.esa.int/web/gaia/dr4',
       'prerelease':'https://www.cosmos.esa.int/web/gaia/dr4-prerelease',
       'release':'https://www.cosmos.esa.int/web/gaia/data-release-4'}

class TextParser(HTMLParser):
    def __init__(self): super().__init__(); self.parts=[]; self.skip=0; self.links=[]
    def handle_starttag(self,tag,attrs):
        if tag in ('style','script'): self.skip+=1
        if tag=='a': self.links.extend(v for k,v in attrs if k=='href')
    def handle_endtag(self,tag):
        if tag in ('style','script'): self.skip=max(0,self.skip-1)
    def handle_data(self,data):
        if not self.skip and data.strip(): self.parts.append(data.strip())


def inspect_votable(path):
    """Inspect actual product fields without interpreting columns as windows."""
    path=Path(path)
    tablefile=parse(path,verify='warn')
    tables=[]
    for item in tablefile.iter_tables():
        names=[f.name for f in item.fields]
        numerical = {}
        for column in ('source_id','transit_id','obs_time_tcb','obs_time_bary_corr','scan_pos_angle'):
            if column not in names: continue
            raw = item.array[column]
            chunks = [np.ma.asarray(v).compressed() for v in raw]
            flat = np.concatenate(chunks) if chunks else np.array([])
            finite = flat[np.isfinite(flat)]
            numerical[column] = dict(dtype=str(raw.dtype), array_lengths=sorted(set(int(np.size(v)) for v in raw)),
                finite_values=int(len(finite)),minimum=finite.min().item() if len(finite) else None,
                maximum=finite.max().item() if len(finite) else None)
        if 'transit_id' in names:
            bits=(np.asarray(item.array['transit_id'],dtype=np.int64)>>15)&3
            numerical['fov_bits']=dict(zip(*[list(map(int,v)) for v in np.unique(bits,return_counts=True)]))
        if {'source_id','transit_id'} <= set(names):
            pairs=list(zip(item.array['source_id'].tolist(),item.array['transit_id'].tolist()))
            numerical['unique_source_transit_keys']=len(set(pairs))
        tables.append(dict(name=item.name,rows=len(item.array),columns=names,numerical=numerical,
            sample_columns=[n for n in names if n.endswith('_samples') or n=='sample_pos_al'],
            source_count=int(len(np.unique(item.array['source_id']))) if 'source_id' in names else None,
            time_fields=[dict(name=f.name,datatype=f.datatype,arraysize=f.arraysize,unit=str(f.unit))
                         for f in item.fields if 'time' in f.name],
            product_class='epoch_image' if 'af19_samples' in names else
                          'epoch_astrometry' if 'centroid_pos_al' in names else 'other'))
    return dict(path=str(path),bytes=path.stat().st_size,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),tables=tables)


def contract_fixture():
    """Hand-constructed draft rows; no simulation-to-native adapter is called."""
    sid=np.int64(4318465066420528000)
    tid=np.int64((1<<57) | (1<<15) | (3<<12))
    flags=np.zeros(20,dtype=np.int16)
    flags[:2]=0x400
    acq=np.full(10,0x40,dtype=np.uint8)
    acq[:2]=0x80
    image=dict(source_id=sid,transit_id=tid,ccd_row=np.int8(3),g_class=np.int8(2),
        ra0=150.,dec0=20.,n_samp_al=np.array([0,12]+[18]*8,dtype=np.int8),n_samp_ac=np.ones(10,dtype=np.int8),
        sample_pos_al=np.arange(10)*.7-400.,sample_pos_ac=np.arange(10)*.2,
        sample_size_al=np.full(10,58.933),sample_size_ac=np.full(10,176.8),
        shear_term_al=np.zeros(10),shear_term_ac=np.full(10,.01),scan_pos_angle=np.arange(10)*3.+20.,
        parallax_factor_al=.25,parallax_factor_ac=-.4,shape_af=np.full(18,11,dtype=np.int8),
        aocs_update=np.zeros(10,dtype=np.int8),ccd_acq_flags=acq,ccd_proc_flags=flags,
        gates=np.zeros(10,dtype=np.int8),background=np.full(10,2.),background_err=np.zeros(10),
        transit_acq_flags=np.int16(0x2030),transit_proc_flags=np.int16(0x24),
        af19_samples=np.arange(156,dtype=float)+100.)
    # Independent calendar arithmetic: J2017.5 is JD2457936.875 TCB;
    # J2010.0 is JD2455197.5, hence 2739.375 days. Use +1 ns test.
    ref_ns=2739*86400*10**9+32400*10**9
    times=ref_ns+np.arange(10,dtype=np.int64)*1_000_000_000+1
    ast=dict(source_id=sid,transit_id=tid,ra0=150.,dec0=20.,ccd_proc_flags=flags[:10].copy(),
        obs_time_tcb=times,obs_time_bary_corr=2e9,
        scan_pos_angle=np.full(10,-99.),parallax_factor_al=-99.)
    return image,ast


def check_contract():
    image,ast=contract_fixture()
    d=native.epoch_image_from_dr4([image],[ast],source_id=image['source_id'],time_mode=native.TIME_MODE,
        exposure_s=4.,variance_provider=lambda context:np.full(18,9.))
    expected_x=image['sample_pos_al'][2:,None]+np.arange(18)*58.933
    expected_time=(np.arange(2,10)*1e9+1+2e9)/(365.25*86400*1e9)
    checks=dict(first_sample_no_half_pixel=bool(np.allclose(d['x'][:,0],expected_x,rtol=0,atol=1e-12)),
        image_scan_geometry_preferred=bool(np.allclose(d['psi'],np.deg2rad(image['scan_pos_angle'][2:]))),
        image_parallax_factor_preferred=bool(np.all(d['plx_factor']==.25)),
        time_barycentric_sign_and_ns=bool(np.allclose(d['t'],expected_time,rtol=0,atol=1e-20)),
        af1_prefix_and_ccd_order=bool(np.array_equal(d['counts'][:,0],image['af19_samples'][12:].reshape(8,18))),
        background_rate_exposure_ac_area=bool(np.all(d['background']==96.)),
        externally_supplied_variance=bool(np.all(d['sigma']==3.)),
        exact_64bit_source_identity=bool(d['source_id']==4318465066420528000),
        fov_bits=bool(np.all(d['fov']==2)),ccd_identity=bool(np.array_equal(d['ccd_index'],np.arange(2,10))),
        approximation_remains_declared=bool(d['metadata']['time_mode']==native.TIME_MODE and not d['metadata']['final_dr4_validated']))
    return dict(kind='SIMULATED draft-schema contract; no released image validation',checks=checks,
        passed=int(sum(checks.values())),total=len(checks),real_image_gate='unavailable',
        geometry_difference='astrometry geometry intentionally conflicts with image geometry')


def fetch_bounded(url,max_bytes=5_000_000):
    # curl uses the installed system trust chain. urllib's bundled environment
    # lacks that chain here. Certificate verification stays enabled.
    result=subprocess.run(['curl','--fail','--location','--silent','--show-error',
        '--max-time','35','--max-filesize',str(max_bytes),url],capture_output=True,check=True)
    if len(result.stdout)>max_bytes: raise ValueError('bounded fetch exceeded 5 MB')
    return result.stdout,dict(url=url,status=200,transport='curl with default certificate verification')



def audit(output,online=True):
    out=Path(output)
    out.mkdir(parents=True,exist_ok=False)
    report=dict(checked_date='2026-11-03',source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        real_image_gate='unavailable: no actual epoch-image product was inspected',
        local_search_scope=[str(LOCAL_ASTROMETRY.parent),str(LOCAL_DRAFT.parent)],contract=check_contract(),official_pages=[])
    report['local_astrometry']=inspect_votable(LOCAL_ASTROMETRY)
    report['local_directory_inventory']={str(p):[f.name for f in p.iterdir() if f.is_file()] for p in (LOCAL_ASTROMETRY.parent,LOCAL_DRAFT.parent)}
    report['draft']=dict(path=str(LOCAL_DRAFT),bytes=LOCAL_DRAFT.stat().st_size,
        sha256=hashlib.sha256(LOCAL_DRAFT.read_bytes()).hexdigest(),citation='Official ZIP dated 2026-06-26; internal draft D.0 dated 2026-05-20; pp.197-218',
        text_path=str(LOCAL_TEXT),text_sha256=hashlib.sha256(LOCAL_TEXT.read_bytes()).hexdigest())
    if online:
        for label,url in PAGES.items():
            record=dict(label=label,url=url)
            try:
                body,meta=fetch_bounded(url)
                (out/f'esa_{label}.html').write_bytes(body)
                parser=TextParser();parser.feed(body.decode('utf-8',errors='replace'))
                text='\n'.join(parser.parts)
                (out/f'esa_{label}.txt').write_text(text)
                record.update(meta,bytes=len(body),sha256=hashlib.sha256(body).hexdigest(),
                    relevant_lines=[s for s in text.splitlines() if any(v in s.lower() for v in
                        ('2 december','epoch image','epoch_image','pre-release','preprocessed','pre-processed','calibration','draft data','2026-06-26'))],
                    relevant_links=[s for s in parser.links if any(v in s.lower() for v in ('dr4','lsf','psf','rowell'))])
            except Exception as error: record['error']=repr(error)
            report['official_pages'].append(record)
        model_url='https://anonftp.cosmos.esa.int/pub/GAIA_PUBLIC_DATA/Gaia_DR4/dr4-prerelease/gaia-dr4-prerelease-draft-data-model_2026-06-26.zip'
        try:
            body,meta=fetch_bounded(model_url)
            archive=zipfile.ZipFile(io.BytesIO(body))
            pdfs=[name for name in archive.namelist() if name.lower().endswith('.pdf')]
            members={name:hashlib.sha256(archive.read(name)).hexdigest() for name in pdfs}
            local_hash=report['draft']['sha256']
            report['live_official_draft']=dict(meta,bytes=len(body),sha256=hashlib.sha256(body).hexdigest(),
                pdf_sha256=members,local_pdf_matches_official=local_hash in members.values())
            (out/'official_draft.zip').write_bytes(body)
        except Exception as error: report['live_official_draft']=dict(url=model_url,error=repr(error))
        query="SELECT schema_name FROM TAP_SCHEMA.schemas WHERE schema_name LIKE 'gaiadr4%'"
        url='https://gea.esac.esa.int/tap-server/tap/sync?'+urllib.parse.urlencode(dict(REQUEST='doQuery',LANG='ADQL',FORMAT='csv',QUERY=query))
        try:
            body,meta=fetch_bounded(url)
            (out/'tap_gaiadr4_schema.csv').write_bytes(body)
            report['archive_schema_query']=dict(meta,query=query,response=body.decode(),sha256=hashlib.sha256(body).hexdigest())
        except Exception as error: report['archive_schema_query']=dict(query=query,error=repr(error))
    report['ledger']=[
        dict(item='Native image availability',status='unavailable',evidence='Known local products contain epoch astrometry only. Official prerelease page lists astrometric time series for 12 sources; official release page gives 2 December 2026. Live archive query returned no gaiadr4 schema; this is corroborating evidence, not a proof about every external endpoint.',next_action='After release fetch one EPOCH_IMAGE product and its matched astrometry without conversion.'),
        dict(item='LSF/PSF calibration availability',status='unverified/unavailable for this audit',evidence='No real instrument calibration file in declared local inputs. The inspected official DR4 product listing has no named LSF/PSF table. This does not prove that final auxiliary calibration will be absent.',next_action='Read final image-processing documentation and obtain independent isolated-star calibration before target inference.'),
        dict(item='Keys, samples, units, order and scan geometry',status='draft contract checked',evidence='Draft pp.197-218 plus hand-constructed fixture. Exact int64 source/transit join; AF1 prefix; AF2-9 order; mas; electron; deg.',next_action='Run same checks on actual raw product and compare flattened DataLink structures.'),
        dict(item='Image time',status='approximation',evidence='Draft pp.197-198 distinguishes image window-center/centroid mixture from astrometric centroid times. pp.179-180: TCB ns from J2010.0; add barycentric correction.',next_action='Verify final image timing transformation or independently quantify target error. Do not claim exact image epochs.'),
        dict(item='Sample noise',status='assumption',evidence='No complete per-sample variance/calibration covariance in inspected draft contract. External generating errors used by simulation.',next_action='Validate supplied Poisson/read/background/correlated-noise model on independent real stars.'),
        dict(item='Window classes',status='restricted',evidence='Only clean ungated g_class=2, nominal 18-sample AF2-9 1D supported. AF1, 2D, WC2, gates, truncation and masks require independent validation.',next_action='Keep unsupported outcomes explicit; validate each new class on actual native examples.'),
        dict(item='Actual prerelease astrometry',status='inspected as astrometry only',evidence='Actual local XML field inventory and source count retained.',next_action='Use for centroid astrometry tests only; no inference about real window response.')]
    (out/'audit.json').write_text(json.dumps(report,indent=2)+'\n')
    (out/'supported_unsupported.md').write_text('# Native-product readiness, 3 November 2026\n\nNo real Gaia CCD window was available in the inspected local inputs. The real-image and real-LSF gates remain unavailable.\n\n'+
        '\n'.join(f"- **{v['item']}: {v['status']}.** {v['evidence']} Next: {v['next_action']}" for v in report['ledger'])+'\n')
    print(json.dumps(dict(contract=report['contract'],local_tables=report['local_astrometry']['tables'],official_pages=report['official_pages'],archive_schema_query=report.get('archive_schema_query')),indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',required=True);p.add_argument('--offline',action='store_true')
    a=p.parse_args();audit(a.out,not a.offline)
