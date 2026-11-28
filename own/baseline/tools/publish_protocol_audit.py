"""Publish the condition-by-metric ledger from the registered targets and verified run exports."""
from functools import lru_cache
from collections import Counter, defaultdict
import csv
from decimal import Decimal
import fcntl
import hashlib
import io
import json
from pathlib import Path
import subprocess
from tempfile import NamedTemporaryFile

def _audited_conditions():
    """condition_id -> VERDICT.json path, for every condition an independent re-audit (audit/reaudit-*/VERDICT.json) rated VERIFIED."""
    base=Path(__file__).resolve().parents[1]
    found={}
    for verdict in sorted((base/'audit').glob('reaudit-*/VERDICT.json')):
        data=json.loads(verdict.read_text())
        for c in data.get('conditions',[]):
            if c.get('verdict')=='VERIFIED' and c.get('condition_id'):
                found[c['condition_id']]=str(verdict.relative_to(base))
    return found
AUDITED=_audited_conditions()

from master_evaluation import EXPECTED, FIELDS
from protocol_config_files import sources as protocol_configs

base = Path(__file__).resolve().parents[1]
ev = base/'evidence'
root = (base/'.artifacts').resolve()
reference_commit = 'c4eab7192'
# The latest committed ledger preceding the requested 10:33 KST reference.
source_files = {
    'community': ('recipes/community_benchmark.py','community-benchmark-scorer pyannote-scorer-protocol community-der-version-comparison community-checkpoint-publication-history community-first-score-metrics-comparison community-first-score-source-msdwild-01226'),
    'diarizen': ('recipes/ami.py','diarizen-original-commands diarizen-checkpoint-publication-history'),
    'dicow': ('recipes/dicow_batches.py','dicow-published-targets dicow-native-batch-order'),
    'nemotron': ('recipes/nemotron.py','nemo-paper-table1 nemo-count-region-matrix nemo-ami-extra-track-attribution nemo-weight-publication-history nemo-paper-source-control-cpu nemo-first-score-card-dependencies nemo-release-source-control-cpu'),
    'lseend': ('tools/verify_lseend_rosters.py','lseend-real-paper-targets lseend-paper-population lseend-ami-release-history lseend-ami-dither-front-end-stages'),
    'moss': ('recipes/moss_release_eval.py','moss-benchmarks moss-movies-publication-versions'),
    'spatex': ('recipes/spatex_recovered_table.py','spatex-public-asset-search spatex-checkpoint-coverage spatex-author-metrics spatex-figure2-targets spatex-activity-objective-control'),
    'dixtral': ('tools/dixtral_qa_native.py','dixtral-native-qa-full-protocol dixtral-asr-protocol dixtral-judge-assets'),
    'phasecoder': ('recipes/phasecoder_locata_diagnostic.py','phase-paper-public-assets phase-checkpoint-availability phase-rsl-test-recording-conditions phase-icml-talk-evaluation phase-locata-overlap-targets'),
    'arraydps': ('recipes/arraydps_spatial_benchmark.py','arraydps-merl-originals arraydps-run-cost'),
}
data_files = {
    'ami': ('locks/ami-audio.json','locks/ami-annotations.json'),
    'aishell': ('locks/aishell4.json',), 'ali': ('evidence/inputs/community-alimeeting-channel1-pilot.json',),
    'callhome': ('evidence/ACCESS.md',), 'dihard': ('locks/dihard-catalog.json',),
    'notsofar': ('locks/nsf-audio.json','locks/nsf-forced.json'), 'msdwild': ('locks/msdwild-official.json','locks/msdwild-audio.json'),
    'ramc': ('locks/ramc-split.json','evidence/inputs/ramc-native-publisher-reference.json','evidence/inputs/ramc-shared-reference-components-full.json'),
    'vox': ('locks/voxconverse-audio.json','locks/voxconverse-refs.json'), 'ava': ('locks/ava-avd.json',),
    'ego4d': ('evidence/inputs/community-repere-ego4d-protocols.json',),'repere':('evidence/inputs/community-repere-ego4d-protocols.json',),
    'movies': ('locks/moss-movies.json','locks/moss-movies-original.json','evidence/inputs/moss-movies-references.json'),
    'podcast': ('locks/moss-google.json',),'sim': ('evidence/inputs/lseend-paper-population.json',),
    'librispeechmix':('locks/librispeechmix-test.json',),'libri2mix':('locks/librimix-test.json',),'libri3mix':('locks/librimix-test.json',),
    'librispeech test-clean':('evidence/inputs/spatex-recovered-table-comparison.json',),
    'locata': ('locks/locata-task3.json','evidence/inputs/phase-locata-official-clock-scores.json'),
    'rsl':('evidence/inputs/phase-rsl-distribution.json',),'nsf-qa':('locks/nsf-qa.json',),
    'mixer':('evidence/inputs/dixtral-asr-protocol.json',),'sms-wsj':('evidence/ARRAYDPS.md',),
    'spatialized':('evidence/inputs/arraydps-merl-originals.json',),
}
failures={
    'community': {'AVA':'The reference and evaluation windows were checked. The remaining full-score difference has no demonstrated upstream cause.',
                  'MSD':'RTTM label serialization was isolated on 01226. The remaining corpus discrepancy is unresolved.'},
    'diarizen': {'AISHELL':'Independent official SoX renders differ by at most two PCM16 units. In L_R004S02C01, the first segment changes powerset decisions with each checkpoint; confusion accounts for most of its DER change. The authors’ actual mono inputs are unknown.'},
    'lseend': {'AMI':'The AMI 8 kHz author files and conversion recipe are unidentified. Controlled SoX dither changes dev speaker decisions.'},
    'moss': {'Movies':'The 800 raw inputs are shared. The collaborator reducer excludes empty references. Both Transformers runs and SGLang-Omni emitted the same 5,973 characters and 1,703 character errors on the capped clip with the fixed paper prompt and release budget. A native budget-only control cut 1,703 to 167 errors there. All 799 other greedy histories ended below 512 tokens. Author request settings and references remain unverified.'},
    'nemotron': {'AMI Test SDM':'Official region counts and inference logs agree. Per-recording publication predictions are unavailable.',
                 'NOTSOFAR1 SC':'Official region counts agree with native logs. The source of the published difference is unresolved.',
                 'NOTSOFAR1 MHM':'The 160 local records use 80 distinct headset mixtures. Author per-device mixture identity remains unverified.',
                 'AliMeeting Test Near':'The 20 local headset mixes are distinct. The author mixing and alignment manifest is unavailable.'},
}


def read(path):
    return json.loads(path.read_bytes())


def write(path,content):
    data=content.encode()
    if path.exists() and path.read_bytes()==data:
        return
    with NamedTemporaryFile(dir=path.parent,delete=False) as stream:
        stream.write(data)
        tmp=Path(stream.name)
    tmp.chmod(0o644)
    tmp.replace(path)


def packed(obj):
    return json.dumps(obj,ensure_ascii=False,sort_keys=True,separators=(',',':'))


def source_cell(r):
    m,ds,c,k=(r[key] for key in ('model','dataset','condition','metric'))
    if m=='community':
        return 'Release card benchmark',ds+' '+(c if ds=='AMI test' else ''),'Community-1 DER'
    if m=='diarizen':
        return 'Table VIII',c,ds+' DER'
    if m=='dicow':
        return 'Table 1',('DiCoW v3.3, oracle' if c.startswith('oracle') else 'DiCoW v3.3, DiariZen'),ds+' tcpWER'
    if m=='nemotron':
        table='Table 1 and release card' if k=='DER_percent' and c!='0.64 s' else 'Release card dataset table'
        return table,'Nemotron 3 Diarization '+c,ds+' '+k
    if m=='lseend':
        table=('III' if ds.startswith('Sim') else 'IV' if ds.startswith('CALLHOME') else 'VII' if ds.startswith('AMI')
               else 'V' if ds.startswith('DIHARD II ') else 'VI')
        return 'Table '+table,'LS-EEND / '+c,ds+' '+k
    if m=='moss':
        return 'Table 2',ds+' / '+k,'Ours'
    if m=='phasecoder':
        return ('Moving-source experiment in main text' if 'task 3' in c else 'Table 1',
                'PhaseCoder-1.5M Small' if '1.5M' in c else 'PhaseCoder-6M Medium',ds+' '+k)
    if m=='dixtral':
        return ('Table 4','Dixtral QA+Summ ft',c.split(', ')[-1]) if ds.startswith('NSF-QA') else ('Table 3','QA+Summ ft',ds+' cpWER')
    if m=='arraydps':
        return c.split(',')[0],c.split(',')[1].strip(),k
    assert m=='spatex'
    if 'cue error' in c or 'Figure2' in k or (c.startswith('4ch fixed') and k=='DOA_drift_deg'):
        return 'Figure 2','SPATEX fixed-4' if 'fixed-array training' in c else 'SPATEX variable-array',c+' '+k
    if c.startswith('4ch fixed'):
        return 'Table 3','SPATEX fixed-4' if 'fixed-array training' in c else 'SPATEX variable-array',k
    if k=='reference_scale_invariant_signal_noise_ratio_i':
        return 'Table 2','SPATEX',c+' SI-SNRi'
    return 'Table 1','Shared (SPATEX)',c+' '+k


def status_for(unit):
    status=unit['status']
    if status!='BLOCKED':
        return status
    ds=unit['dataset'].lower()
    if ds.startswith(('dihard','callhome','repere','ego4d','mixer')):
        return 'BLOCKED_ACCESS'
    return 'BLOCKED_ASSET'


def checkpoint(unit,releases,hub):
    model,key=unit['model'],unit['checkpoint']
    if 'unavailable' in key.lower() or 'unreleased' in key.lower():
        return None,[],{}
    name='diarizen-v2' if model=='diarizen' and key==hub['diarizen-v2']['revision'] else model
    purposed=[r for r in releases if r['model']==name and (r['file'].endswith(('.ckpt','.bin','.npz','.nemo','.safetensors','.pt')) or name=='phasecoder')]
    if name in ('arraydps','lseend'):
        purposed=[r for r in purposed if r['sha256']==key]
        revision=None
    else:
        revision=key
        if name in hub:
            assert key==hub[name]['revision']
    if model=='diarizen':
        purposed += [dict(r,file='embedding/'+r['file']) for r in releases if r['model']=='embedding' and r['file'].endswith('.bin')]
    assert purposed,(model,key)
    return revision,purposed,{r['file']:r['sha256'] for r in purposed}


def evidence_path(value):
    if not value: return None
    if value.startswith('evidence/'): return value
    candidate=base/'.artifacts/outputs'/value
    return str(candidate.relative_to(base)) if candidate.exists() else None


@lru_cache(None)
def file_hash(path):
    with (base/path).open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def update_comparison(baseline, units):
    path=base/'root_cause_report.md'
    before, marked=path.read_text().split('<!-- condition comparison starts -->')
    _, after=marked.split('<!-- condition comparison ends -->')
    accepted_now={tuple(u[k] for k in FIELDS) for u in units if u['status']=='PASS'}
    accepted_before={k for k,u in baseline.items() if u['status']=='PASS'}
    previous_failures={k for k,u in baseline.items() if u['all_metrics_in_both_runs']=='True' and k not in accepted_before}
    assert len(previous_failures)==27
    table=['| Model | Total | Measured | Independent | Previous PASS | Current PASS | New PASS | Revoked PASS | Status |',
           '|---|---:|---:|---:|---:|---:|---:|---:|---|']
    totals=[0]*7
    complete=0
    with (ev/'model-status.csv').open() as f:
        for row in csv.DictReader(f):
            model=row['model']
            considered={k for k in baseline if k[0]==model}
            old=accepted_before&considered
            new=accepted_now&considered
            values=[len(considered),int(row['units_with_any_full_split_measurement']),int(row['units_with_all_metrics_measured_twice']),
                    len(old),len(new),len(new-old),len(old-new)]
            assert values[0]==int(row['units']) and values[4]==int(row['fully_reproduced_units'])
            totals=[a+b for a,b in zip(totals,values,strict=True)]
            complete+=int(values[0]==values[4])
            table.append('| '+' | '.join([model,*map(str,values),row['model_status']])+' |')
    assert totals[0]==149 and totals[3]==20 and totals[4]==len(accepted_now)
    table.append('| '+' | '.join(['전체',*map(str,totals),f'전체 조건 통과 모델 {complete}/10'])+' |')
    priority={k for k in baseline if k[0]!='arraydps'}
    n=len(accepted_now&priority)
    table+=['',f'엄격한 통과율은 {totals[4]/totals[0]:.2%}다. ArrayDPS를 제외한 9종은 {n}/{len(priority)}({n/len(priority):.2%})이다. '
            f'기준 시점의 독립 미통과 27개 중 새로 PASS로 전환한 조건은 {len(previous_failures&accepted_now)}개다.']
    write(path,before+'<!-- condition comparison starts -->\n\n'+'\n'.join(table)+'\n\n<!-- condition comparison ends -->'+after)


def build(rows,units):
    sources=read(base/'locks/sources.json')
    released=read(ev/'releases.json')
    hub=read(base/'locks/hub.json')
    papers={r['model']:r['paper_url'] for r in read(ev/'paper-versions.json')}
    byunit=defaultdict(list)
    for r in rows: byunit[tuple(r[k] for k in FIELDS)].append(r)
    prefix=subprocess.check_output(['git','-C',base,'rev-parse','--show-prefix'],text=True).strip()
    snap=subprocess.check_output(['git','-C',base,'show',reference_commit+':'+prefix+'evidence/master-evaluation.csv'],text=True)
    baseline={tuple(r[k] for k in FIELDS):r for r in csv.DictReader(io.StringIO(snap))}
    assert len(units)==len(byunit)==len(baseline)==149 and set(baseline)==set(byunit)
    assert sum(r['status']=='PASS' for r in baseline.values())==20
    # Independent audit 2026-11-28: the master table as committed just before the audit (eec25f943), to name withdrawn PASSes.
    pre_audit_snapshot=subprocess.check_output(['git','-C',base,'show','eec25f943:'+prefix+'evidence/master-evaluation.csv'],text=True)
    pre_audit={tuple(r[k] for k in FIELDS):r['status'] for r in csv.DictReader(io.StringIO(pre_audit_snapshot))}
    post_hoc=read(base/'research_baseline/post_hoc_decisions.json')['decisions']
    nemo={(r['dataset'],r['latency']):r for r in read(ev/'inputs/nemo-count-region-matrix.json')['matrix']}
    models={}
    configurations={}
    exported=[]
    conditions={}
    for unit in units:
        key=tuple(unit[k] for k in FIELDS)
        m,ck,ds,c=key
        source=sources['ts-asr' if m=='dicow' else m]
        condition_id=m+'-'+hashlib.sha256(packed(key).encode()).hexdigest()[:16]
        assert condition_id not in conditions
        rev,assets,digests=checkpoint(unit,released,hub)
        if m not in models:
            recipe,files=source_files[m]
            model_sources=[f'evidence/inputs/{n}.json' for n in files.split()]
            assert all((base/p).is_file() for p in [recipe,*model_sources])
            models[m]=dict(repository=source['url'],commit=source['commit'],paper=papers.get(m),
                           release_card=('https://huggingface.co/'+hub[m]['id']+'/blob/'+hub[m]['revision']+'/README.md') if m in hub else None,
                           local_entry_point=recipe,method_evidence=model_sources,
                           published_cells_evidence='evidence/inputs/published-cell-audit.json',
                           checkpoint_variants={})
        models[m]['checkpoint_variants'][ck]=dict(revision=rev,files=assets)
        data=next((ps for name,ps in data_files.items() if ds.lower().startswith(name)),None)
        assert data and all((base/p).is_file() for p in data),ds
        status=status_for(unit)
        metric_rows=byunit[key]
        notes=list(dict.fromkeys(r['notes'] for r in metric_rows if r['notes']))
        scope_note=next((v for prefix,v in failures.get(m,{}).items() if ds.startswith(prefix)),None)
        if status=='PASS':
            cause=''
        elif scope_note:
            cause=scope_note
        else:
            cause=' '.join(notes) or ('No demonstrated root cause. Full raw scoring or repetition outstanding.')
        # Not circular any more (audit/diarization/FINDINGS.md M5): a PASS whose protocol or input rests on a decision taken after a
        # result was known says so, from research_baseline/post_hoc_decisions.json.
        decisions=[d for d in post_hoc if d['model']==m and any(ds.startswith(prefix) for prefix in d['datasets'])]
        adopted=[d for d in decisions if d['adopted']]
        protocol=('verified_post_hoc_disclosed' if adopted else 'verified') if status=='PASS' else 'unverified'
        # Re-audit 2026-11-29 (audit/reaudit-community/VERDICT.json PF1): "verified" columns are no longer read off the status. They
        # say verified only where an independent re-audit's VERDICT.json lists this condition_id as VERIFIED; a PASS without one
        # says what was measured, nothing more.
        audited=AUDITED.get(condition_id)
        dataset=('verified_independent_audit' if audited else 'measured_not_independently_verified' if status=='PASS' else 'unverified')
        before=pre_audit.get(key)
        audit_verdict=('PROVISIONAL' if status=='PROVISIONAL' else
                       'PROVISIONAL' if before=='PASS' and status=='PROTOCOL_UNVERIFIED' else
                       'INVALID' if before=='PASS' and status!='PASS' else '')
        if m=='nemotron' and ds in ('AMI Test SDM','NOTSOFAR1 SC'):
            dataset='verified_public_input'
        if m in ('lseend','diarizen') and ds.startswith('AMI') and status!='PASS':
            dataset='verified_source_roster'
        if m=='diarizen' and ds.startswith('AISHELL'):
            dataset='verified_source_roster'
        refs=list(dict.fromkeys(p for r in metric_rows for k in ('evidence','independent') if (p:=evidence_path(r[k]))))
        commands=set()
        for p in refs:
            folder=base/p
            if (folder/'command.json').is_file():
                commands.add(str((folder/'command.json').relative_to(base)))
        lower=ds.lower()
        split=next((name for token,name in [('few.val','few.val'),('dev+eval','dev+eval'),(' dev','dev'),('test_eval92','test_eval92'),(' eval','eval'),('test','test'),('part 2','Part 2'),('part2','Part 2'),('phase2','phase2')] if token in lower),ds)
        if lower.startswith('notsofar') or 'dihard' in lower: split='eval'
        if m=='moss': split={'Movies':'validation','Podcast':'validation','AliMeeting':'test','AISHELL-4':'AISHELL-4 test / collaborator validation'}[ds]
        if m=='diarizen' and ds=='AMI SDM': split='test'
        if m in ('dicow','dixtral') and ds.startswith(('AMI','Libri','Mixer')): split='test'
        if ds.startswith('LibriSpeechMix'): split='test-clean'
        if m=='spatex': split='generated test scenes from LibriSpeech test-clean'
        data=list(data)
        if m=='nemotron' and ds=='AMI Test SDM':
            data.append('evidence/inputs/nemo-ami-sdm-manual-event-overlap.json')
            if c.startswith('0.32'):
                data.append('evidence/inputs/nemo-ami-sdm-headset-events.json')
        direct_ids=m=='dicow' and any('-diar-direct-' in p for p in refs)
        if m=='dicow' and ds=='AMI SDM':
            data.append('evidence/inputs/dicow-ami-sdm-conditioning-full.json')
            turns='diar-direct' if direct_ids else ('diar' if c.startswith('DiariZen') else 'oracle')
            receipt=f'evidence/inputs/dicow-ami-sdm-{turns}-ctc-native-all-emma-score.json'
            if (base/receipt).is_file():
                measured=read(base/receipt)
                history=read(ev/'inputs/dicow-emma-publication-history.json')
                official=history['ami_roster_history'][history['as_of_commit']]
                traced=read(ev/'inputs/dicow-ami-sdm-conditioning-full.json')['recordings']
                assert measured['official_reference_sha256']==official['sha256']
                assert set(measured['hypothesis_sha256'])==set(traced)==set(official['recordings'])
                assert measured['recordings']==len(traced)==16
                assert all(len(row['raw_audio_sha256'])==64 for row in traced.values())
                data.append(receipt)
                if status!='PASS':
                    dataset='verified_source_roster'
                if turns=='oracle' and status=='PARTIAL':
                    cause='The complete primary run is within tolerance. Independent raw inference and scoring are outstanding.'
                elif turns=='diar':
                    cause=('The diagnostic run assigned reference identities to the predicted RTTMs. '
                           'The release consumes the original RTTM speaker labels. Six meetings lost target activity '
                           'for unmapped speakers in the reference-aligned path.')
        if m=='dicow' and ds in ('AMI SDM','AMI IHM-mix'):
            data.append('evidence/inputs/dicow-emma-publication-history.json')
            channel='sdm' if ds=='AMI SDM' else 'ihm'
            turns='diar-direct' if direct_ids else ('diar' if c.startswith('DiariZen') else 'oracle')
            if status=='PASS':
                pair=f'evidence/inputs/dicow-ami-{channel}-{turns}-native-paired.json'
                record=read(base/pair)
                assert len(record['rows'])==16 and record['runs']==[Path(path).name for path in refs]
                data.append(pair)
            control=f'evidence/inputs/dicow-ami-{channel}-{turns}-ctc-native-all-emma-meeteval-043.json'
            if (base/control).is_file():
                data.append(control)
        if m=='dixtral' and ds=='NSF-QA eval' and 'speaker summary' in c:
            data.append('evidence/inputs/dixtral-native-summary-repetitions.json')
            data.append('evidence/inputs/dixtral-summary-repeat-score-sensitivity.json')
            data.append('evidence/inputs/dixtral-native-summary-attention-masks.json')
            data.append('evidence/inputs/dixtral-native-summary-text-suffix.json')
            data.append('evidence/inputs/dixtral-native-summary-attention-gpu.json')
            cause+=' In a paired prefix, selecting a different occurrence changed five-reference ROUGE-L in 25 of 112 complete speaker/device prompts. The author repeat-selection rule is unconfirmed.'
            cause+=' In two original GPU batches, identical target Q/K/V first diverged at the SDPA output. The greedy choices diverged at token 40 and changed this one five-reference score by 3.3052 points.'
        if m in ('community','diarizen') and ds.startswith('RAMC'):
            data.append('evidence/inputs/ramc-plaquet-overlap-recipe-full.json')
        if m=='community' and ds.startswith('AliMeeting'):
            data.extend(['evidence/inputs/community-alimeeting-plaquet-textgrid-full.json',
                         'evidence/inputs/community-alimeeting-independent-full-native.json',
                         'evidence/inputs/community-alimeeting-tier-effect.json',
                         'evidence/inputs/community-alimeeting-tier-raw-comparison.json'])
            cause+=' Meeting R8004_M8006_MS805 loses a distinct speaker on numeric-label RTTM serialization. Original TextGrid speaker names remove this artifact. Both native runs still score 21.146653% DER.'
        if m=='community' and ds.startswith('MSD'):
            data.append('evidence/inputs/community-msdwild-fork-uem-full.json')
        if m=='dicow' and ds=='AMI SDM' and c.startswith('DiariZen'):
            data.append('evidence/inputs/dicow-ami-sdm-diar-native-mask-pair.json')
        if m=='diarizen' and ds.startswith('RAMC'):
            data.append('evidence/inputs/diarizen-ramc-protocol-history.json')
            for run in refs:
                control='evidence/inputs/'+Path(run).name+'-label-control-full.json'
                if (base/control).is_file():
                    data.append(control)
        if ds.lower().startswith('ali') and m!='community':
            data=['evidence/inputs/nemo-count-region-matrix.json'] if m=='nemotron' else (
                ['evidence/inputs/moss-alimeeting-source-to-input.json'] if m=='moss' else ['evidence/inputs/diarizen-alimeeting-pair.json'])
        if ds.startswith('AISHELL') and m=='moss':
            data.extend(['locks/moss-aishell.json', 'evidence/inputs/moss-aishell-original-first-13-pair.json',
                         'evidence/inputs/moss-aishell-original-first-17-pair.json'])
        if ds=='AliMeeting' and m=='moss':
            data.extend(['evidence/inputs/moss-alimeeting-first-12-pair.json',
                         'evidence/inputs/moss-alimeeting-first-17-pair.json'])
        if m=='moss' and (ds=='AliMeeting' or ds.startswith('AISHELL')):
            data.append('evidence/inputs/moss-meeting-challenge-turn-order-full.json')
            settings['reference_order_control']='The corpus challenge TextGrid readers and the registered references preserve the same per-speaker text order in all 20 recordings. On 17 paired recordings the alternative reference order changes CER. The MOSS paper reference ordering is unconfirmed.'
        if m=='dixtral':
            data.append('evidence/inputs/dixtral-isca-proceedings.json')
        if m=='moss' and (ds=='Podcast' or (ds=='Movies' and 'untimed' not in c)):
            data.append('evidence/inputs/moss-evaluation-label-history.json')
        if ds=='NSF-QA eval' and m=='dixtral':
            data.extend(['evidence/inputs/dixtral-native-qa-progress-1092-1156.json',
                         'evidence/inputs/dixtral-native-qa-paired-1092.json'])
        if m=='spatex':
            data.append('evidence/inputs/spatex-source-export-hashes.json')
            names={'4ch fixed':'fixed','2–8 matched':'matched','2–8 unmatched':'unmatched'}
            if c in names:
                data.append(f'evidence/inputs/spatex-demo-duration-{names[c]}.json')
            if c=='2–8 unmatched':
                data.append('evidence/inputs/spatex-unmatched-geometry-roster-500.json')
        if ds.startswith('AISHELL') and m=='diarizen':
            variant='diarizen-v2' if '4-speaker' in c else 'diarizen'
            data.extend('evidence/inputs/'+name+'.json' for name in (
                variant+'-aishell-independent', variant+'-sox-dither', 'diarizen-aishell-error-components-full',
                variant+'-sox-powerset',variant+'-vbx-render-control',variant+'-embedding-render-control'))
        if m=='diarizen' and ds.startswith('MSDWild'):
            data.append('evidence/inputs/diarizen-native-minibatch-msdwild.json')
        if m=='lseend' and ds.startswith('AMI'):
            data.append('evidence/inputs/lseend-author-fork-recipe.json')
            data.append('evidence/inputs/lseend-decoder-revisions-dev-meeting.json')
        if m=='lseend' and ds=='AMI eval': split='test'
        if m=='lseend' and ds=='AMI dev': data+=['locks/ami-dev-ihm.json']
        if m=='phasecoder' and ds.startswith('LOCATA') and 'task 3' not in c:
            data=['evidence/inputs/phase-static-tracked-geometry.json','evidence/inputs/phase-comparator-source-masks.json']
        if m=='phasecoder' and ds.startswith('RSL') and 'dev' in ds.lower():
            data.append('evidence/inputs/phase-rsl-distribution-history.json')
            data.append('evidence/inputs/phase-rsl-complete-corpus-inventory.json')
            if '6M' in c:
                data.append('evidence/inputs/phase-rsl-dev-independent.json')
                data.append('evidence/inputs/phase-rsl-stereo-coverage-bounds.json')
                data.append('evidence/inputs/phase-rsl-duration-transfer.json')
                data.append('evidence/inputs/phase-rsl-utterance-generation-available.json')
                data.extend(['evidence/inputs/phase-rsl-archive-metadata.json',
                             'evidence/inputs/phase-rsl-utterance-generation.json',
                             'evidence/inputs/phase-rsl-utterance-order-pilot.json',
                             'evidence/inputs/phase-rsl-utterance-order-full.json',
                             'evidence/inputs/phase-rsl-utterance-order-waveforms.json'])
        if m=='phasecoder' and ds.startswith('RSL') and c.startswith('6M,'):
            data.append('evidence/inputs/phase-rsl-source-class.json')
        if m=='dixtral' and ds=='LibriSpeechMix 1 speaker':
            original=read(ev/'inputs/dixtral-lsmix1-references-2620.json')
            expected=read(ev/'inputs/dixtral-asr-protocol.json')['table_3'][ds]
            assert original['cutset_sha256']==expected['cutset_sha256']
            assert original['official_release_sha256']==read(ev/'inputs/librispeech-test-clean.json')['archive_sha256']
            assert original['roster_size']==original['independently_decoded_recordings']==expected['cuts']==2620
            assert original['original_and_segment_reference_differences']==[]
            assert original['normalized_reference_words']==original['original_normalized_words']==53116
            if status!='PASS':
                dataset='verified_source_roster'
            data.append('evidence/inputs/dixtral-lsmix1-references-256.json')
            data.extend(['evidence/inputs/dixtral-lsmix1-references-2620.json',
                         'evidence/inputs/dixtral-asr-reference-inputs-full.json'])
            data.append('evidence/inputs/dixtral-asr-group-cost.json')
            data.extend(['evidence/inputs/dixtral-cp312-edit-alignment.json',
                         'evidence/inputs/dixtral-torch28-vs-210-independent-lsmix1-references-32.json',
                         'evidence/inputs/dixtral-torch210-lsmix1-references-32.json'])
            data.extend(['evidence/inputs/dixtral-torch210-lsmix1-references-512.json',
                         'evidence/inputs/dixtral-torch210-lsmix1-references-1024.json',
                         'evidence/inputs/dixtral-torch28-vs-210-independent-lsmix1-references-512.json'])
        if m=='phasecoder' and '1.5M' in c:
            data.append('evidence/inputs/phase-weights-all-trees.json')
        config_files=protocol_configs(m,ck,ds,c,source['commit'])
        for entry in config_files:
            configurations[entry['url']]=entry
        settings=dict(description=c,implementation=models[m]['local_entry_point'],method_sources=models[m]['method_evidence'],
                      released_configurations=[entry['url'] for entry in config_files])
        if m=='dixtral' and ds!='Mixer 6 CH4':
            masks={'AMI SDM':'ami-sdm','NOTSOFAR-1 Small-SDM':'nsf','NSF-QA eval':'nsf',
                   'LibriSpeechMix 1 speaker':'lsmix-1','LibriSpeechMix 2 speakers':'lsmix-2','LibriSpeechMix 3 speakers':'lsmix-3'}
            key_mask=masks[ds]
            data.append('locks/dixtral-torch210-cuda.json')
            if key_mask=='lsmix-1':
                data.append('evidence/inputs/dixtral-pinned-runtime-handoff.json')
                for device in ('cpu','cuda'):
                    item=f'evidence/inputs/dixtral-torch-version-{device}-pilot.json'
                    if (base/item).is_file():
                        data.append(item)
                    replay=f'evidence/inputs/dixtral-asr-postprocessing-{device}.json'
                    if (base/replay).is_file():
                        data.append(replay)
                    normalized=f'evidence/inputs/dixtral-asr-normalization-{device}.json'
                    if (base/normalized).is_file():
                        data.append(normalized)
            data.extend(['evidence/inputs/dixtral-mask-history-origins.json',
                         f'evidence/inputs/dixtral-{key_mask}-mask-history-full.json'])
            settings['speaker_activity_mask']='The release at paper submission and the pinned code mark frames using interval floor/ceil. The public tree at checkpoint upload averaged sample activity within frames.'
            for stage in ('mask-decoding','mask-encoder'):
                item=f'evidence/inputs/dixtral-{key_mask}-{stage}.json'
                if (base/item).is_file():
                    data.append(item)
            if ds=='AMI SDM':
                data.append('evidence/inputs/dixtral-ami-inputs-full.json')
        run_protocol={}
        for ref in refs:
            folder=base/ref
            for name in ('protocol.json','command.json','runtime.json','configuration.json'):
                path=folder/name
                if not path.is_file(): continue
                item=read(path)
                if isinstance(item,dict):
                    selected={k:v for k,v in item.items() if isinstance(v,(str,int,float,bool)) or v is None}
                elif name=='command.json' and isinstance(item,list):
                    selected=item
                else: selected={}
                run_protocol[str(path.relative_to(base))]={'sha256':file_hash(str(path.relative_to(base))),'settings':selected}
        if run_protocol: settings['observed_launch_settings']=run_protocol
        if m=='nemotron':
            settings.update(sample_rate_hz=16000,precision='bf16',batch_size=32,collar_seconds=0,ignore_overlap=False,chunk_left_context=0,
                            counting_source='nemo/collections/asr/metrics/der.py::_count_speakers_in_manifest_region',
                            streaming_source='models/nemotron/README.md in the pinned release',explicit_arguments='recipes/nemotron.py')
            audit=nemo.get((ds,c))
            if audit:
                settings['raw_runs']={k:{f:v[f] for f in ('raw_environment','manifest_sha256','command_sha256','streaming','feature_budget_seconds','distinct_audio_hashes','sessions')} for k,v in audit['runs'].items()}
                settings['timestamp_branch_regression']='evidence/inputs/nemo-timestamp-mode-full.json'
            if (ds,c)==('AMI Test SDM','0.32 s'):
                settings['first_overcount_intervals']='evidence/inputs/nemo-ami-first-extra-tracks-publication.json'
                settings['cache_state_at_first_overcount']='evidence/inputs/nemo-ami-first-extra-tracks-release.json'
            if 'NOTSOFAR' in ds:
                pairs = f'evidence/inputs/nemo-nsf-paired-microphones-{c.split()[0]}.json'
                if (base/pairs).is_file():
                    settings['microphone_pairs']=pairs
            if ds=='NOTSOFAR1 MHM':
                data.extend(['evidence/inputs/nemo-nsf-chime-headset-full.json',
                             'evidence/inputs/nemo-nsf-headset-native-batches-full.json'])
                settings['headset_source_control']='The challenge IHM reader resolves both device IDs of each meeting to the same participant lapels. The forced-alignment speaker rosters agree for all 160 entries. The NVIDIA per-device mixed input and weighting remain unverified.'
                settings['batch_order_control']='The recorded posterior metadata and official manifest sorter agree. Both device entries for every meeting were in the same batch with identical posteriors, at all four latencies in both raw runs.'
        if m=='moss' and ds=='Podcast':
            data.extend(['evidence/inputs/moss-podcast-extent.json','evidence/inputs/moss-podcast-stop-control.json',
                         'evidence/inputs/moss-podcast-error-bounds-full.json','evidence/inputs/moss-terminal-forward-pilot.json',
                         'evidence/inputs/moss-podcast-native-request-full.json','evidence/inputs/moss-podcast-terminal-paired-episodes.json',
                         'evidence/inputs/moss-terminal-history-pilot.json','evidence/inputs/moss-podcast-terminal-prefix-14.json',
                         'evidence/inputs/moss-podcast-server-memory-control.json','evidence/inputs/moss-podcast-encoder-partition-cpu.json',
                         'locks/moss-vllm-sources.json','evidence/inputs/moss-vllm-podcast-frontend-pilot.json',
                         'evidence/inputs/moss-vllm-podcast-frontend-full.json',
                         'evidence/inputs/moss-podcast11-native-serving-coverage.json',
                         'evidence/inputs/moss-podcast11-first-text-difference.json',
                         'evidence/inputs/moss-podcast-terminal-prefix-15.json',
                         'evidence/inputs/moss-podcast-terminal-prefix-16.json',
                         'evidence/inputs/moss-podcast11-cuda-frontend-decode.json'])
            settings['frontend_first_difference_control']='On episode 11, replacing only Whisper input features inside Transformers with the native serving features left its first 100 tokens identical. Both variants first differ from the serving tokens at index 99.'
            settings['frontend_comparison']='The 25 original recordings produce identical logical prompt IDs, chunk lengths and FP32 Mel tensors in the CPU Transformers, SGLang and vLLM frontend controls. All recordings exceed both pinned vLLM default limits of 25 MiB per upload and 600 seconds per decode. The vLLM input comparison admitted each whole recording offline.'
            cause+=' On val_000011 environment B emitted its highest probability raw token, EOS, leaving 49,182 output tokens and 975.52 seconds of reference speech. Both installations generated the same text.'
            settings['observed_generation_termination']='Among the first 16 independent decodes, six recorded the final forward logits. EOS ranked first in all six. Unique transcript endings place the untranscribed reference at 0, 975.52, 77.86, 868.45, 886.06 and 1489.545 seconds in files 10 through 15.'
            settings['native_serving_control']='The first whole-episode SGLang request exhausted GPU memory in Whisper. With the successful Movies memory reservation, episode 11 decoded 16,384 tokens and ended with EOS with 15,652 admitted output tokens unused. Its final six spoken words uniquely match the reference 919.00 seconds before the end. The Transformers output leaves 975.52 seconds. Both requests used the same whole audio and checkpoint.'
            settings['terminal_word_control']='Two PCM-verified windows on either side of the independently observed EOS in validation file zero.'
            settings['length_lower_bounds']='Preserve the complete reference and each observed transcript length. Sum absolute length differences per recording, or per optimally matched speaker for cpCER.'
            cause+=' The 25 decoded output lengths alone imply a CER floor of 24.0565% and a speaker-length cpCER floor of 24.8561%. The paper-time long-recording decode settings remain unverified.'
        if m=='moss' and ds in ('Movies','Podcast'):
            data.append('evidence/inputs/moss-http-response-full.json')
            settings['http_text_extraction']='The released HTTP response builder and evaluator preserved the scored text for all 800 Movies clips and 25 Podcast episodes in the primary decode.'
        if m=='moss' and ds=='Movies':
            settings['annotation_scope']='Same 800 raw inputs in both reference versions, one shared publication cell per metric. Keep condition IDs separate.'
            settings['reducer_audit']='evidence/inputs/moss-normalized-release-movies.json'
            settings['matched_full_request']='evidence/inputs/moss-native-full-movie-comparison.json'
            settings['collaborator_request_control']='evidence/inputs/moss-native-movies-ci-request-effects.json'
            settings['token_budget_exposure']='evidence/inputs/moss-movies-budget-exposure.json'
            if 'untimed' not in c:
                data.extend(['locks/moss-mova-eval.json','evidence/inputs/moss-mova-scorer-3.json',
                             'evidence/inputs/moss-mova-scorer-800.json','evidence/inputs/moss-mova-speaker-ids.json'])
                settings['related_scorer_control']='On the two identical 800-clip transcripts the MOVA scorer measured CER 8.200419% and cpCER 16.002097%. Matching the collaborator character filtering, reference eligibility and numeric speaker IDs reproduced its counts in every eligible clip. The MOSS paper-time scorer remains unconfirmed.'
        if m=='moss' and ds in ('AISHELL-4','AliMeeting'):
            data.append('evidence/inputs/moss-long-meeting-endpoints.json')
            prefix='moss-aishell-original' if ds=='AISHELL-4' else 'moss-alimeeting'
            data.append('evidence/inputs/'+prefix+'-first-8-pair.json')
            if ds=='AISHELL-4':
                data.append('evidence/inputs/moss-aishell-tail-control.json')
        if m=='phasecoder' and ds.startswith('RSL'): settings['implementation']='recipes/phasecoder_rsl_dev.py' if 'dev' in ds else 'recipes/phasecoder_rsl.py'
        if m=='dicow':
            settings['speaker_order_source']='evidence/inputs/dicow-native-batch-order.json'
            if ds.startswith('Libri'):
                settings['mixture_batch_membership']='evidence/inputs/dicow-mixture-pair-membership.json'
            settings['batching']='TS-ASR dataset-index enumeration and two-speaker evaluation minibatches'
            if c.startswith('DiariZen'):
                settings['speaker_ids']='Predicted RTTM labels from prepare_diar_cutset_from_rttm_dir.py, in the cutset named in create_emma_submission_dicow.sh'
                data.append('evidence/inputs/dicow-direct-predicted-ids.json')
                data.append('evidence/inputs/dicow-diar-scripts-at-submission.json')
                data.append('evidence/inputs/dicow-direct-predicted-roster.json')
                if ds=='AMI IHM-mix':
                    data.append('evidence/inputs/dicow-ihm-direct-diarization-pair.json')
                if ds=='AMI SDM':
                    data.append('evidence/inputs/dicow-direct-encoder-control.json')
                    for stage in ('primary-prefix-6','primary-full','independent-full'):
                        receipt=f'evidence/inputs/dicow-direct-sdm-{stage}.json'
                        if (base/receipt).is_file():
                            data.append(receipt)
        if m=='spatex':
            settings['paper_scene_identity']='Original evaluation WAVs and a generator proven to match them are unavailable. Reconstructed source and seed checks are in the evidence.'
            settings['predecessor_room_comparison']='evidence/inputs/spatex-predecessor-rir.json'
        paired_diagnostic={}
        if m=='spatex' and c=='2–8 matched':
            report='evidence/inputs/spatex-recovered-table-comparison.json'
            matched=read(base/report)['subsets']['3_var_match']
            raw=root/'outputs/spatex-recovered-seed'
            manifest=matched['microphones']['inputs_sha256']
            assert file_hash(raw/'3_var_match-500-inputs.json')==manifest
            if all(f'default-batch-{device}_500' in matched for device in ('cuda','cpu')):
                data.extend([report,'evidence/inputs/spatex-entry-precision-3_var_match.json'])
                for device,role in [('cuda','a'),('cpu','b')]:
                    measurement=matched[f'default-batch-{device}_500']
                    folder=raw/f'table-default-batch-{device}/3_var_match/500'
                    command=read(folder/'command.json')
                    assert command['device']==device and command['input_hash_manifest']==manifest
                    assert measurement['eval_batch_size']==8 and measurement['scenes']==500
                    assert measurement['receipt_sha256']==file_hash(folder/'completed.json')
                    assert measurement['command_sha256']==file_hash(folder/'command.json')
                    for metric,values in measurement['metrics'].items():
                        diagnostic=paired_diagnostic.setdefault(metric,dict(
                            input_manifest_sha256=manifest,scenes=500,batch_size=8,
                            status='BLOCKED_ASSET',evidence=report))
                        diagnostic['environment_'+role]=values['reproduced']
                        diagnostic['receipt_sha256_'+role]=measurement['receipt_sha256']
                assert len(paired_diagnostic)==7 and all('environment_b' in v for v in paired_diagnostic.values())
                cause=('The corrected seed gives the published microphone counts on 500 recovered scenes. '
                       'Seven released table metrics were measured in both environments. '
                       'Identity of the original two-second WAVs remains unverified.')
        if m=='lseend' and ds.startswith('AMI'):
            settings['audio']='8 kHz mono; author resampling filter and original renders unresolved'
            data.extend(['evidence/inputs/lseend-oracle-effect.json',
                         'evidence/inputs/lseend-official-compiled-evaluation.json',
                         'locks/ami-manual-archives.json','evidence/inputs/lseend-ami-manual-full.json',
                         'evidence/inputs/lseend-ami-segment-conversion-full.json'])
            settings['reference_control']='All 16,157 RTTM intervals equal the unions of original word intervals by speaker in AMI 1.6.1 and 1.6.2. The upstream CALLHOME timing conversion preserves all 26,672,500 AMI frame labels.'
        if m=='arraydps' and ds.startswith('Spatialized'):
            storage_report='evidence/inputs/arraydps-residual-storage-projection.json'
            storage=read(base/storage_report)
            data.append(storage_report)
            if source_cell(metric_rows[0])[0]=='Table 5':
                data.append('evidence/inputs/arraydps-profiler-cpu-control.json')
            if '3Mix' in ds:
                data.extend(['evidence/inputs/arraydps-pesq-vad-trace.json',
                             'evidence/inputs/arraydps-pesq-vad-trace-independent.json'])
            settings.update(sample_rate_hz=8000,sampling_steps=400,trials_per_mixture=5,source='recipes/arraydps_spatial_benchmark.py',
                            resume_environment_audit='evidence/inputs/arraydps-resume-environment-audit.json',
                            output_storage_audit=storage_report)
            if status in ('PARTIAL','RUNNING') and storage['projected_remaining_npz_bytes']>storage['free_filesystem_bytes']:
                cause+=' The four MERL tables together project %.2f GB of remaining waveform outputs across both installations, with %.2f GB available at the storage audit.'%(
                    storage['projected_remaining_npz_bytes']/1e9,storage['free_filesystem_bytes']/1e9)
        if m=='dixtral' and ds.startswith('NSF'):
            settings['batch_evidence']='evidence/inputs/dixtral-native-qa-full-protocol.json'
            data.append('evidence/inputs/dixtral-pinned-qa-handoff.json')
        independent=str(unit['all_metrics_in_both_runs']).lower()=='true'
        conditions[condition_id]=dict(model=m,checkpoint_key=ck,dataset=ds,split=split,condition=c,dataset_evidence=data,
            dataset_verification=dataset,protocol_verification=protocol,command_files=sorted(commands),
            protocol_settings=settings,dataset_evidence_sha256={p:file_hash(p) for p in data},
            run_evidence=refs,protocol_notes=notes,status=status,previous_status=baseline[key]['status'],
            independently_measured_all_metrics=independent,metrics={})
        for r in metric_rows:
            table,row,col=source_cell(r)
            conditions[condition_id]['metrics'][r['metric']]=dict(table=table,row=row,column=col,published=float(r['published']))
            metric_note=r['notes']
            if diagnostic:=paired_diagnostic.get(r['metric']):
                diagnostic.update({f'signed_delta_{role}':diagnostic['environment_'+role]-float(r['published']) for role in ('a','b')})
                conditions[condition_id]['metrics'][r['metric']]['historical_seed_diagnostic']=diagnostic
                metric_note+=(' Same-condition diagnostic using the historical generation seed and default batch 8 on 500 scenes: '
                              f"A={diagnostic['environment_a']:.8f}, B={diagnostic['environment_b']:.8f}. "
                              'The nine-metric unit also includes direction measurements from a different evaluator.')
            delta=lambda field: '' if r[field] in ('',None) else str(abs(Decimal(str(r[field]))-Decimal(str(r['published']))))
            if status=='PASS':
                assert independent and r['absolute_tolerance'] not in ('',None)
                assert all(float(delta(k))<=float(r['absolute_tolerance']) for k in ('observed','independent_observed'))
            exported.append(dict(condition_id=condition_id,model=m,paper_table=table,paper_row=row,paper_column=col,
                official_repository=source['url'],commit=source['commit'],checkpoint_key=ck,checkpoint_revision=rev,
                checkpoint_sha256=packed(digests),dataset=ds,split=split,evaluation_condition=c,metric=r['metric'],
                published_score=r['published'],environment_a_score=r['observed'],environment_b_score=r['independent_observed'],
                signed_difference_a=r['delta'],signed_difference_b=r['independent_minus_published'],
                absolute_difference_a=delta('observed'),absolute_difference_b=delta('independent_observed'),
                allowed_tolerance=r['absolute_tolerance'],within_tolerance_a=r['first_within_tolerance'],
                within_tolerance_b=r['independent_within_tolerance'],dataset_verified=dataset,protocol_verified=protocol,
                all_metrics_measured_independently=independent,
                independent_inference_verified=('verified_independent_audit' if audited else
                    'two_runs_measured_see_protocol_scope' if independent else 'pending'),
                status=status,previous_status_1033=baseline[key]['status'],status_before_audit=before,audit_verdict=audit_verdict,
                post_hoc_decisions=packed([d['id'] for d in decisions]),root_cause=cause,evidence_path=packed(refs+data),
                metric_notes=metric_note))
    assert Counter(v['model'] for v in conditions.values())==EXPECTED
    file=io.StringIO(newline='')
    writer=csv.DictWriter(file,fieldnames=exported[0],lineterminator='\n')
    writer.writeheader()
    writer.writerows(exported)
    write(base/'master_evaluation.csv',file.getvalue())
    manifest=dict(reference_snapshot_commit=reference_commit,unit_key=list(FIELDS),acceptance='PROTOCOL.md',official_configuration_files=configurations,models=models,conditions=conditions)
    write(base/'official_protocol_manifest.json',json.dumps(manifest,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    update_comparison(baseline,units)
    return conditions


if __name__=='__main__':
    with (root/'metrics-publish.lock').open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX)
        with (ev/'results.csv').open() as metrics,(ev/'master-evaluation.csv').open() as conditions:
            units=build(list(csv.DictReader(metrics)),list(csv.DictReader(conditions)))
            print(len(units),Counter(r['status'] for r in units.values()))
