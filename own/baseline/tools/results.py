"""Assemble results from raw-run evidence and refuse incomplete split comparisons."""
import csv
from functools import lru_cache
import hashlib
import json
import re
from pathlib import Path

BASE=Path(__file__).resolve().parents[1]
ROOT=(BASE/'.artifacts').resolve()
OUT=ROOT/'outputs'
HUB=json.loads((BASE/'locks/hub.json').read_text())
SOURCES=json.loads((BASE/'locks/sources.json').read_text())
AMI=json.loads((BASE/'evidence/inputs/ami-recordings.json').read_text())
rows=[]

@lru_cache(maxsize=None)
def file_hash(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def add(model,dataset,condition,metric,target,actual,status,evidence,independent='',notes='',independent_value=None,checkpoint=None):
    direct = {'lseend': 'lseend/ami.ckpt', 'arraydps': 'arraydps/model_ckpt.pt'}
    if model in direct:
        ckpt = json.loads((BASE/'locks/direct.json').read_text())[direct[model]]['sha256']
    else:
        ckpt = HUB[model]['revision'] if model in HUB else SOURCES[model]['commit']
    rows.append(dict(model=model,checkpoint=checkpoint or ckpt,dataset=dataset,condition=condition,metric=metric,
        published=target,observed=actual,delta=None if actual is None else actual-target,status=status,
        evidence=evidence,independent=independent,independent_observed=independent_value,notes=notes))


def confirm_ami(folder,chan,engine):
    expected={v['session']:v for v in AMI if v['channel']==chan}
    assert len(expected)==16
    if engine=='nemo':
        manifest=[json.loads(i) for i in (folder/'audio.jsonl').read_text().splitlines()]
        assert len(manifest)==16
        for row in manifest:
            p=Path(row['audio_filepath'])
            v=expected[p.stem]
            assert p.resolve()==(ROOT/'data/ami'/v['file']).resolve() and row['duration']==v['frames']/16000
            assert file_hash(p.resolve())==v['sha256']
            assert Path(row['rttm_filepath']).resolve()==(ROOT/'src/forced/AMI/test'/(p.stem+'.rttm')).resolve()
        assert {p.stem for p in (folder/'rttm').glob('*.rttm')}==set(expected)
        assert 'No saved prediction tensors found' in (ROOT/'logs'/(folder.name+'.log')).read_text()
        cmd=json.loads((folder/'command.json').read_text())
        assert 'collar=0' in cmd and 'ignore_overlap=false' in cmd and 'compile_encoder=false' in cmd
    else:
        rs=json.loads((folder/'recordings.json').read_text())
        assert len(rs)==16 and {v['uri'] for v in rs}==set(expected)
        for row in rs:
            assert row['input_sha256']==expected[row['uri']]['sha256']
            assert hashlib.sha256((folder/(row['uri']+'.rttm')).read_bytes()).hexdigest()==row['output_sha256']


def evaluate(model,dataset,condition,expected,run,repeat,validate,protocol_note=''):
    folder=OUT/run
    second=OUT/repeat if repeat else None
    raw,rep={},{}
    for dest,table in ((folder,raw),(second,rep)):
        if dest and (dest/'score.json').is_file():
            validate(dest)
            table.update(json.loads((dest/'score.json').read_text()))
    # DER, SCA and MAE are also printed on the release evaluation card.
    passed=lambda table: all(abs(table[k]-v)<= (0.01 if k=='speaker_count_MAE' else 0.10) for k,v in expected.items())
    outcome='NOT_EVALUATED'
    if raw:
        outcome='SCORE_MISMATCH' if not passed(raw) else 'AWAITING_INDEPENDENT_RUN'
        if rep and passed(raw):
            if model=='nemotron':
                cmds=[json.loads((p/'command.json').read_text()) for p in (folder,second)]
                assert cmds[0][0]!=cmds[1][0]
            else:
                for folder_name,env_name in [(folder.name,model),(second.name,model+'-independent')]:
                    assert (ROOT/'env'/env_name/'pyvenv.cfg').is_file()
                    assert str(ROOT/'env'/env_name/'lib') in (ROOT/'logs'/(folder_name+'.log')).read_text()
            outcome='FULLY_REPRODUCED' if passed(rep) else 'INDEPENDENT_MISMATCH'
    if raw and protocol_note and outcome!='SCORE_MISMATCH':outcome='PROTOCOL_UNVERIFIED'
    for k,t in expected.items():
        add(model,dataset,condition,k,t,raw.get(k),outcome,run if raw else '',repeat if rep else '',notes=protocol_note,independent_value=rep.get(k))


for channel,reference in [('sdm',19.9),('ihm',17.0)]:
    evaluate('community','AMI test',channel,{'DER_percent':reference},'community-'+channel,
             'community-independent-'+channel,lambda d:confirm_ami(d,channel,'community'))
for channel,dataset,ref,expected_n in [('aishell4','AISHELL-4 test',11.7,20),('alimeeting','AliMeeting test channel 1',20.3,20),
                                     ('voxconverse','VoxConverse v0.3 test',11.2,232)]:
    folder=OUT/('community-'+channel)
    val=None
    if (folder/'score.json').exists():
        records=json.loads((folder/'recordings.json').read_text())
        assert len(records)==len({i['uri'] for i in records})==expected_n
        val=json.loads((folder/'score.json').read_text())['DER_percent']
    add('community',dataset,'collar 0, overlap included','DER_percent',ref,val,
        'NOT_EVALUATED' if val is None else ('SCORE_MISMATCH' if abs(val-ref)>.10 else 'AWAITING_INDEPENDENT_RUN'),folder.name)
for dataset,ref,licensed in [('AVA-AVD',44.6,False),('CALLHOME Part 2',26.7,True),('DIHARD 3 full',20.2,True),
                            ('Ego4D dev',46.8,True),('MSDWild',22.8,False),('RAMC',20.8,False),
                            ('REPERE phase2',8.9,True)]:
    add('community',dataset,'collar 0, overlap included','DER_percent',ref,None,
        'BLOCKED' if licensed else 'NOT_EVALUATED','',notes='Complete licensed audio unavailable in this workspace.' if licensed else '')
# The pinned evaluation card also lists full-set speaker counting metrics.
nemo_datasets={'DIHARD III':None,'CALLHOME-Part2':None,'AliMeeting Test Near':'ali-near',
               'AliMeeting Test Far':'ali-far','AMI Test MHM':'ihm','AMI Test SDM':'sdm',
               'NOTSOFAR1 MHM':'nsf-mhm','NOTSOFAR1 SC':'nsf-sc'}
def confirm_nemo(folder,channel):
    if channel in ('sdm','ihm'):
        return confirm_ami(folder,channel,'nemo')
    rows=[json.loads(s) for s in (folder/'audio.jsonl').read_text().splitlines()]
    filename={'nsf-mhm':'mhm.json','ali-near':'ali-mhm.json'}.get(channel,'manifest.json')
    roster={r['session']:r for r in json.loads((ROOT/'data/nemotron-eval'/filename).read_text()) if r['condition']==channel}
    assert len(rows)==len(roster)==(160 if channel.startswith('nsf-') else 20)
    assert {p.stem for p in (folder/'rttm').glob('*.rttm')}==set(roster)
    for r in rows:
        p=Path(r['audio_filepath'])
        verified=roster[p.stem]
        assert p.resolve()==Path(verified['file']).resolve()
        assert Path(r['rttm_filepath']).resolve()==Path(verified['ref']).resolve()
        assert file_hash(p.resolve())==verified['sha256']
        assert file_hash(Path(r['rttm_filepath']).resolve())==verified['reference_sha256']
        assert r['duration']==verified['frames']/16000
    assert 'No saved prediction tensors found' in (ROOT/'logs'/(folder.name+'.log')).read_text()
section=''
for line in (ROOT/'models/nemotron/README.md').read_text().splitlines():
    if line.startswith('#'):
        section=line[5:].strip() if line.startswith('#### ') else ''
    if section not in nemo_datasets or not line.startswith('| `Nemotron-3-Diarization`'):
        continue
    parts=[v.strip().replace('**','') for v in line.strip('|').split('|')]
    latency=parts[1].split()[0]
    metrics=dict(zip(('DER_percent','SCA_percent','speaker_count_MAE'),map(float,parts[-3:])))
    extra={'DIHARD III':['1_4','5_9'],'CALLHOME-Part2':['2','3','4','5','6'],
           'NOTSOFAR1 MHM':['3_4','5_7'],'NOTSOFAR1 SC':['3_4','5_7']}.get(section,[])
    assert len(extra)==len(parts[2:-3])
    metrics.update({f'DER_{group}_spk_percent':float(v) for group,v in zip(extra,parts[2:-3])})
    channel=nemo_datasets[section]
    primary='nemo-sdm-tiled' if (channel,latency)==('sdm','30.4') else f'nemo-{channel}-{latency}'
    if channel:
        evaluate('nemotron',section,latency+' s',metrics,primary,f'nemo-independent-{channel}-{latency}',
                 lambda d:confirm_nemo(d,channel),'Eight meetings have unequal headset lengths. Pad silent tail to the longest input; author mix bytes unavailable.' if channel=='ali-near' else '')
    else:
        for k,t in metrics.items():
            add('nemotron',section,latency+' s',k,t,None,'BLOCKED','',notes='Complete licensed evaluation audio unavailable in this workspace.')
ls=OUT/'ls-ami-main'
assert len(list(ls.glob('*.h5')))==16
add('lseend','AMI eval','mixed headsets, 8 kHz, no median filter','DER_percent',20.76,
    json.loads((ls/'score.json').read_text())['DER_percent'],'SCORE_MISMATCH',ls.name,
    notes='Author demo RTTM exact. Paper-era vs current logits exact on IS1009a. Cause of full-set difference unconfirmed.')
dev=OUT/'ls-ami-dev'
dev_score=None
if (dev/'score.json').exists():
    assert len(list(dev.glob('*.h5')))==18
    dev_score=json.loads((dev/'score.json').read_text())['DER_percent']
add('lseend','AMI dev','mixed headsets, 8 kHz, no median filter','DER_percent',20.97,dev_score,
    'NOT_EVALUATED' if dev_score is None else 'SCORE_MISMATCH' if abs(dev_score-20.97)>.1 else 'AWAITING_INDEPENDENT_RUN',dev.name)
for corpus,ref,ckpt,settings in [('CALLHOME Part 2',12.11,'ch','8 kHz, 0.25 s collar, median filter'),
         ('DIHARD II eval',27.58,'dih2','8 kHz, no median filter'),('DIHARD III eval',19.61,'dih3','8 kHz, no median filter')]:
    digest=json.loads((BASE/'locks/direct.json').read_text())[f'lseend/{ckpt}.ckpt']['sha256']
    add('lseend',corpus,settings,'DER_percent',ref,None,'BLOCKED','',checkpoint=digest,
        notes='Published checkpoint verified. Complete licensed evaluation recordings unavailable in this workspace.')
for condition,target,path,second in [('AMI SDM',14.0,'diarizen-gpu-batch4-sdm','diarizen-independent-sdm-3'),
                                     ('AliMeeting test',12.5,'diarizen-alimeeting','diarizen-independent-alimeeting'),
                                     ('AISHELL-4 test',9.8,'diarizen-aishell4','diarizen-independent-aishell4')]:
    def read_dscore(name):
        file=OUT/name/'dscore.txt'
        if not name or not file.exists():return None
        data=re.findall(r'^\*+ OVERALL \*+\s+([\d.]+)',file.read_text(),re.M)
        if not data:
            return None
        manifest=json.loads((file.parent/'recordings.json').read_text())
        expected=16 if condition=='AMI SDM' else 20
        assert len(manifest)==len({r['uri'] for r in manifest})==expected
        for r in manifest:
            assert hashlib.sha256((file.parent/(r['uri']+'.rttm')).read_bytes()).hexdigest()==r['output_sha256']
        if condition=='AMI SDM':confirm_ami(file.parent,'sdm','diarizen')
        return float(data[0])
    score=read_dscore(path)
    independent=read_dscore(second)
    status='NOT_EVALUATED' if score is None else ('SCORE_MISMATCH' if abs(score-target)>.1 else
            'AWAITING_INDEPENDENT_RUN' if independent is None else
            'FULLY_REPRODUCED' if abs(independent-target)<=.1 else 'INDEPENDENT_MISMATCH')
    add('diarizen',condition,'WavLM Large 80%, 16 s, VBx','DER_percent',target,score,status,path,second if independent is not None else '',independent_value=independent)
for dataset,metric,target,filename in [('4ch fixed','reference_scale_invariant_signal_noise_ratio_i',12.9,'1_4ch_fixed'),
        ('2–8 matched','reference_scale_invariant_signal_noise_ratio_i',14.23,'3_var_match'),
        ('2–8 unmatched','reference_scale_invariant_signal_noise_ratio_i',13.82,'4_var_unmatch')]:
    path=OUT/'spatex-gpu-regenerated/metrics'/(filename+'.txt')
    value=None
    if path.exists():
        lines=[x.split() for x in path.read_text().splitlines() if x and not x.startswith('#')]
        value=float(dict(zip(lines[0],lines[1]))[metric])
    add('spatex','LibriSpeech test-clean, 500 generated mixtures',dataset,metric,target,value,
        'BLOCKED','spatex-gpu-regenerated' if value is not None else '',notes='Diagnostic regenerated WAVs. Original fixed evaluation WAVs/hashes unverified.')
for condition,targets in [
    ('2–8 matched',dict(reference_signal_noise_ratio_i=14.81,pesq_nb=3.41,stoi=.891,delta_IPD_mean=.615,
                        delta_ITD_gccphat_mean=6.,delta_ILD_mean=.165,DOA_drift_deg=2.871,Pres_at_5_percent=90.4)),
    ('4ch fixed',dict(delta_IPD_mean=.614,delta_ITD_gccphat_mean=5.)),
    ('9–10 matched',dict(reference_scale_invariant_signal_noise_ratio_i=15.04)),
    ('9–10 unmatched',dict(reference_scale_invariant_signal_noise_ratio_i=15.98,reference_signal_noise_ratio_i=16.26,
                          pesq_nb=3.65,stoi=.923,delta_IPD_mean=.604,delta_ITD_gccphat_mean=6.89,delta_ILD_mean=.203,
                          DOA_drift_deg=1.235,Pres_at_5_percent=97.0))]:
    values={}
    if condition in ('2–8 matched','4ch fixed'):
        stem='3_var_match' if condition=='2–8 matched' else '1_4ch_fixed'
        file=OUT/'spatex-gpu-regenerated/metrics'/(stem+'.txt')
        if file.exists():
            lines=[l.split() for l in file.read_text().splitlines() if l and not l.startswith('#')]
            values=dict(zip(lines[0][1:],map(float,lines[1][1:])))
    for metric,target in targets.items():
        add('spatex','LibriSpeech test-clean, 500 generated mixtures',condition,metric,target,values.get(metric),
            'BLOCKED','spatex-gpu-regenerated' if metric in values else '',notes='Original benchmark WAVs/hashes unavailable for comparison.')
for dataset,cond,metrics,why,path in [
    ('RSL2019 test','6M, 80 recordings',{'MAE_deg':11.63,'Acc10_percent':82.31},'Documented board channels 1–4. Unverified angular convention and author speech-active frames.','phase-rsl'),
    ('LOCATA dev+eval','6M, NAO first 8, tasks 1+2',{'MAE_deg':7.44,'Acc10_percent':86.96},'Released corpus has 16+15 recordings, paper uses 16+14. Population and multi-source frame rule unconfirmed.','phase-locata')]:
    for metric,target in metrics.items():add('phasecoder',dataset,cond,metric,target,None,'BLOCKED',path,notes=why)
for metric,target in [('SDR_dB',15.8),('SI_SDR_dB',15.0),('PESQ',3.38),('eSTOI',.865)]:
    add('arraydps','SMS-WSJ test_eval92','ArrayDPS-A, mics 1/3/5, 1332 mixtures',metric,target,None,
        'BLOCKED','arraydps-prior.pt',notes='Missing complete WSJ0 si_et_20 source audio or SMS-WSJ observation/early/tail.')
for metric,target in [('content_accuracy',73.0),('emotion_accuracy',47.6),('gender_accuracy',95.5),('ROUGE-L',41.4)]:
    val=None
    summary=OUT/'dixtral-summary/rouge.json'
    if metric=='ROUGE-L' and summary.exists():
        doc=json.loads(summary.read_text())
        assert doc['recordings']==160 and doc['prompts']==758
        val=doc['rougeL_percent']
    add('dixtral','NSF-QA eval','far-field, QA fine-tuned',metric,target,val,'BLOCKED' if metric!='ROUGE-L' else
        ('NOT_EVALUATED' if val is None else 'SCORE_MISMATCH' if abs(val-target)>.1 else 'AWAITING_INDEPENDENT_RUN'),
        'dixtral-summary' if metric=='ROUGE-L' else 'dixtral-example-2',notes='Public eval question counts differ from Table 1. compute_qa_metrics exports answers without the published judge. Summary references cover 379 speakers.')
for corpus,target in [('AISHELL-4',(14.84,15.83,.99)),('AliMeeting',(24.86,22.17,-2.69)),('Podcast',(5.97,7.37,1.40)),('Movies',(6.36,12.76,6.40))]:
    for metric,t in zip(('CER_percent','cpCER_percent','delta_cp_pp'),target):
        folder=OUT/('moss-aishell-2' if corpus=='AISHELL-4' else 'moss-ali-mean')
        val=None
        if corpus in ('AISHELL-4','AliMeeting') and (folder/'score.json').is_file():
            report=json.loads((folder/'score.json').read_text())
            assert report['metrics']['count']==20
            key={'CER_percent':'cer_no_spk','cpCER_percent':'cp_cer','delta_cp_pp':'delta_cer'}[metric]
            val=report['metrics_percent'][key]
        add('moss',corpus,'0.9B, paper v7 Table 2',metric,t,val,
            'BLOCKED' if corpus in ('Podcast','Movies') else 'NOT_EVALUATED' if val is None else 'PROTOCOL_UNVERIFIED',folder.name if val is not None else '',
            notes='SGLang collaboration release located. Movies800 and GoogleTime duration statistics differ from paper Table 1. AISHELL collaboration mono is original channel 1. Paper specifies channel mean.')
for dataset,target,k,n in [('Movies',(6.36,12.76,6.40),'movies',800),('Podcast',(5.97,7.37,1.4),'google',25),
                            ('AISHELL-4',(14.84,15.83,.99),'aishell',20)]:
    folder=OUT/('moss-'+k)
    values={}
    if (folder/'score.json').is_file():
        assert len(list(folder.glob('val_*.json')))==n
        values=json.loads((folder/'score.json').read_text())['metrics_percent']
    for metric,key,t in zip(('CER_percent','cpCER_percent','delta_cp_pp'),('cer_no_spk','cp_cer','delta_cer'),target):
        add('moss',dataset,'SGLang collaboration release '+k,metric,t,values.get(key),
            'PROTOCOL_UNVERIFIED' if values else 'NOT_EVALUATED',folder.name,
            notes='Direct comparison requires same original paper evaluation population and channel.')
for corpus,ref,diar in [('AMI SDM',14.5,18.6),('AMI IHM-mix',11.0,15.2),('NOTSOFAR-1 Small-SDM',16.0,26.6)]:
    for condition,t in [('oracle',ref),('DiariZen',diar)]:
        suffix={'AMI SDM':'ami-sdm','AMI IHM-mix':'ami-ihm','NOTSOFAR-1 Small-SDM':'nsf'}[corpus]
        folder=OUT/('dicow-'+suffix+'-'+('oracle' if condition=='oracle' else 'diar'))
        val=None
        if (folder/'score.json').exists():
            report=json.loads((folder/'score.json').read_text())
            assert report['recordings']==(160 if suffix=='nsf' else 16)
            val=report['tcpWER_percent']
        add('dicow',corpus,condition+' tcpWER, 5 s collar','tcpWER_percent',t,val,
            'NOT_EVALUATED' if val is None else 'SCORE_MISMATCH' if abs(val-t)>.1 else 'AWAITING_INDEPENDENT_RUN',folder.name,
            notes='Training repository beam=5 CTC=0.2. Demo outputs are ineligible.')
dest=BASE/'evidence/results.csv'
with dest.open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n');w.writeheader();w.writerows(rows)
print(len(rows),'metric rows')
