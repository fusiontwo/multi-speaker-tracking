"""Build the post-hoc practical ledger without writing any frozen input."""
import csv
import hashlib
from collections import defaultdict, Counter
from decimal import Decimal
import json
from pathlib import Path

D = Decimal
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PREV = 'audit/resolution-20261207/'
OLD = 'audit/completion-20261203/'
PASS = 'PRACTICAL PASS'
UNVERIFIED = 'NUMERICAL PASS / PROTOCOL UNVERIFIED'
READY = 'RESEARCH READY'
FIX = 'NEEDS FIX'
BLOCK = 'BLOCKED'


def read(path):
    return json.loads((ROOT/path).read_text(), parse_float=str)


def csvrows(path):
    with (ROOT/path).open(newline='') as f:
        return list(csv.DictReader(f))


def tolerance(r):
    m = r['metric']
    if m.startswith('DER_') or m in ('cpWER_percent','tcpWER_percent'):
        return '.5'
    if m in ('MAE_deg','DOA_drift_deg','ROUGE-L'):
        return '1'
    if m in ('Acc10_percent','Pres_at_5_percent','SCA_percent') or m.endswith('_accuracy'):
        return '2'
    if 'signal_noise_ratio' in m or m=='Figure2_reference_SI_SNRi_dB':
        return '.2'
    if m in ('speaker_count_MAE','stoi','pesq_nb'):
        return '.01'
    # Half the closest published comparison gap, as specified in the policy.
    if r['source_table']=='Table 3':
        return {'delta_IPD_mean':'.0345','delta_ITD_gccphat_mean':'1.085'}[m]
    if r['condition']=='2–8 matched':
        return {'delta_IPD_mean':'.0105','delta_ITD_gccphat_mean':'1.275','delta_ILD_mean':'.0005'}[m]
    assert r['condition']=='9–10 unmatched'
    return {'delta_IPD_mean':'.0155','delta_ITD_gccphat_mean':'.525','delta_ILD_mean':'.003'}[m]


def role(r):
    if r['model']=='community':
        return 'release benchmark'
    if r['model']=='nemotron':
        if r['metric']!='DER_percent':
            return 'card supplementary'
        if r['condition']=='0.64 s':
            return 'release benchmark'
    return 'paper core'


def measurements(r):
    m, ds = r['model'],r['dataset']
    if m=='community' and ds.startswith('MSDWild'):
        s=read(OLD+'community/august-score.json')
        assert s['recordings']==s['same_current_scorer']==490 and not s['independent_disagreements']
        return [s['historical_DER'],None], 'August CPU FP32 single full run', OLD+'community/august-score.json'
    if m=='diarizen' and ds.startswith('AISHELL'):
        tag='diarizen-v2' if '4-speaker' in r['condition'] else 'diarizen'
        s=read(PREV+'diarizen-repeatable.json')[tag]
        assert s['byte_identical']==len(s['meetings'])==20
        return s['der'], 'SoX -R mono, full A/B', PREV+'diarizen-repeatable.json'
    if r['condition_id']=='nemotron-c20512e00ac555e4':
        return [r['component_A'],r['component_B']], 'paired component runs, both sides', 'research_baseline/paper_faithful/nemotron_20261202.csv'
    return [r['A'] or None,r['B'] or None], r['basis'], r['evidence']


def review(r):
    m, ds, c = r['model'], r['dataset'], r['condition']
    if r['status']=='PASS':
        return True, 'Frozen acceptance evidence', '', 'FINAL_REPRODUCTION_LEDGER.csv'
    if r['status'].startswith('BLOCKED'):
        issued = {
            'spatex':'Official fixed-4 97.pt unavailable. Local retraining fails G3.',
            'phasecoder':'Official 1.5M unavailable. Local arbitrary-array retraining fails G4.',
            'dixtral':('Licensed Mixer 6 CH4 audio required.' if ds.startswith('Mixer') else 'Author QA judging prompt, grading and official evaluation inputs required.'),
            'lseend':('Original 500-mixture simulation manifest/audio required.' if ds.startswith('Sim') else 'Licensed benchmark audio or access required.')
        }.get(m,'Licensed benchmark audio or access required.')
        return False, 'Official run unmeasured', issued, 'FINAL_REPRODUCTION_LEDGER.csv'
    if ds.startswith('RAMC'):
        return False, 'Reconstructed scoring reference', 'Obtain official RTTM and UEM.', 'FINAL_MODEL_READINESS.md'
    if m=='community':
        return True,'August public pipeline 365704d; 490 few.val, native and independent scorers.', '', OLD+'community/august-full-registration.md'
    if m=='diarizen':
        return True,'20 test recordings; matched input digests, registered mono downmix, author dscore.', '', PREV+'diarizen-repeatable.json'
    if m=='dicow':
        if ds.startswith('Libri3'):
            return True,'3,000 unique sessions, speaker conditioning and 5 s collar verified independently.', '', OLD+'dicow/adjudication.md'
        return True,'160 sessions, matched references and per-speaker outputs, official Small-SDM conditioning.', '', OLD+'dicow/nsf-decisions.json'
    if m=='dixtral':
        if ds.startswith('NSF-QA'):
            return False,'Reconstructed summary scoring', 'Author device roster and ROUGE reduction required.', 'audit/dixtral-meeting-followup/FINDINGS.md'
        return True,'Released oracle mask and cpWER; checked full manifest and word counts, native subset replay.', ('' if ds=='AMI SDM' else 'Acoustic input induces native decoder repetition.'), 'audit/dixtral-meeting-followup/asr-results.json'
    if m=='nemotron':
        if ds in ('AliMeeting Test Near','NOTSOFAR1 MHM'):
            return False,'Local headset sum; author mixture unverified.', 'Obtain author mix or recording-level equivalence.', 'FINAL_BASELINE_REPRODUCTION_REPORT.md'
        return True,('Original CUDA, public single-channel input.' if ds=='NOTSOFAR1 SC' else '16 GB compatible batching; full roster, channel, latency and DER scorer; original maximal batch needs more VRAM.'),'',PREV+'nemo-vram.json'
    if m=='spatex':
        return True,'Release epoch 85; author test scenes, geometry and cue, table-specific scoring.', '', 'research_baseline/paper_faithful/spatex_official_20261202.csv'
    if m=='lseend':
        return True,'AMI Mix-Headset, 8 kHz, S5; official mask and scorer checked on stored posteriors.', ('Oracle SAD still exceeds practical DER.' if 'oracle' in c else ''),PREV+'lseend-oracle.json'
    assert m=='phasecoder'
    if ds.startswith('RSL2019'):
        return False,'Released 6M, local RSL frame selection and normalization.', 'Author frame selection and normalization needed for the paper comparison.', OLD+'phasecoder/release-protocol.json'
    return False,'Released 6M inference verified; denominator/roster unresolved.', 'Author speech mask, no-output handling, split and aggregation required.', OLD+'phasecoder/release-protocol.json'


def build():
    # Practical v1.0 is a decision against this specific published register.
    frozen = {
        'FINAL_REPRODUCTION_LEDGER.csv': 'fc05bd8763c065ed190139bcf50ecb9fbd6a1d563a9cbb0e64a9d3415d844b7d',
        'audit/strict-review-20261208/metrics.csv': '4299d90d4ec565c74fcd9c2669cc3b74be72825a878ab1ae6815db0c1d938424',
        'FINAL_GEMMA_METRICS.csv': '561debf6fa9d99ee02fe71c356966f806cc22f5de279ad77de1e9a38d1c65817',
    }
    for path, digest in frozen.items():
        if hashlib.sha256((ROOT/path).read_bytes()).hexdigest() != digest:
            raise ValueError(f'The frozen December 8 input has changed: {path}')
    groups=defaultdict(list)
    for r in csvrows('audit/strict-review-20261208/metrics.csv'):
        groups[r['condition_id']].append(r)
    strict={r['condition_id']:r for r in csvrows('FINAL_REPRODUCTION_LEDGER.csv')}
    assert groups.keys()==strict.keys() and len(groups)==126 and sum(map(len,groups.values()))==283
    assert len(csvrows('FINAL_GEMMA_METRICS.csv')) == 24
    ledger=[]
    for cid, rows in groups.items():
        r=rows[0]
        verified, protocol, issue, proof=review(r)
        numeric={}
        for v in rows:
            values,track,evidence=measurements(v)
            tol=tolerance(v)
            errors=[str(abs(D(x)-D(v['paper']))) if x is not None else None for x in values]
            numeric[v['metric']]=dict(role=role(v),paper=v['paper'],unit=v['unit'],A=values[0],B=values[1],
                abs_error_A=errors[0],abs_error_B=errors[1],strict_tolerance=v['tolerance'] or None,
                practical_tolerance=tol,within=[D(x)<=D(tol) if x is not None else None for x in errors],
                strict_A=v['A'] or None,strict_B=v['B'] or None,track=track,evidence=evidence,
                source_table=v['source_table'],source_url=v['source_url'])
        assert len(numeric) == len(rows), f'Duplicate metric in {cid}'
        core=[v for v in numeric.values() if v['role']!='card supplementary']
        in_range=all(any(x is not None for x in v['within']) and False not in v['within'] for v in core)
        complete_sides=[side for side in ['A','B'] if all(v[side] is not None for v in numeric.values())]
        if r['status'].startswith('BLOCKED'):
            status=BLOCK
        elif verified:
            status=PASS if in_range else FIX
        elif in_range:
            status=UNVERIFIED
        elif r['model']=='phasecoder':
            status=READY
        else:
            status=BLOCK
        if status==PASS and len(complete_sides)<2:
            # These two full single runs have documented independent scoring or native replay.
            assert complete_sides==['A'] and cid in ('community-f71bf35e7f4007f1','dixtral-14786e75dc303cf8')
        if status==FIX and not issue:
            issue='Verified protocol, published metric outside practical tolerance.'
        assert strict[cid]['final_status']==r['status'] and (r['status']!='PASS' or status==PASS)
        ledger.append(dict(condition_id=cid,model=r['model'],dataset=r['dataset'],split=r['split'],condition=r['condition'],
            strict_status=r['status'],practical_status=status,display_status='STRICT PASS' if r['status']=='PASS' else status,
            full_measurement_sides='+'.join(complete_sides) or 'none',core_within_tolerance=in_range,
            protocol_verified=verified,protocol=protocol,evidence=proof,reason=protocol if status==PASS else issue,
            additional_experiment='no; frozen' if status==PASS else ('targeted repair' if status==FIX else 'requires specified evidence'),
            remaining_issue=issue,metrics=json.dumps(numeric,ensure_ascii=False,separators=(',',':'))))
    assert sum(r['strict_status']=='PASS' for r in ledger)==35
    dest=(ROOT/'PRACTICAL_REPRODUCTION_LEDGER.csv').resolve()
    tmp=dest.with_suffix('.pending')
    with tmp.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=ledger[0],lineterminator='\n')
        writer.writeheader()
        writer.writerows(ledger)
    tmp.replace(dest)
    for m in dict.fromkeys(x['model'] for x in ledger):
        print(m,dict(Counter(x['practical_status'] for x in ledger if x['model']==m)))
    return ledger


if __name__=='__main__':
    build()
