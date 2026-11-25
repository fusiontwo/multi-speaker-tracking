"""Assemble results from raw-run evidence and refuse incomplete split comparisons."""
import csv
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


def add(model,dataset,condition,metric,target,actual,status,evidence,independent='',notes='',independent_value=None):
    direct = {'lseend': 'lseend/ami.ckpt', 'arraydps': 'arraydps/model_ckpt.pt'}
    if model in direct:
        ckpt = json.loads((BASE/'locks/direct.json').read_text())[direct[model]]['sha256']
    else:
        ckpt = HUB[model]['revision'] if model in HUB else SOURCES[model]['commit']
    rows.append(dict(model=model,checkpoint=ckpt,dataset=dataset,condition=condition,metric=metric,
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


def evaluate(model,dataset,condition,expected,run,repeat,validate):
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
                assert (ROOT/'env'/(model+'-independent')/'pyvenv.cfg').is_file()
            outcome='FULLY_REPRODUCED' if passed(rep) else 'INDEPENDENT_MISMATCH'
    for k,t in expected.items():
        add(model,dataset,condition,k,t,raw.get(k),outcome,run if raw else '',repeat if rep else '',independent_value=rep.get(k))


for channel,reference in [('sdm',19.9),('ihm',17.0)]:
    evaluate('community','AMI test',channel,{'DER_percent':reference},'community-'+channel,
             'community-independent-'+channel,lambda d:confirm_ami(d,channel,'community'))
# The pinned evaluation card also lists full-set speaker counting metrics.
nemo_datasets={'DIHARD III':None,'CALLHOME-Part2':None,'AliMeeting Test Near':'ali-near',
               'AliMeeting Test Far':'ali-far','AMI Test MHM':'ihm','AMI Test SDM':'sdm',
               'NOTSOFAR1 MHM':'nsf-mhm','NOTSOFAR1 SC':'nsf-sc'}
def confirm_nemo(folder,channel):
    if channel in ('sdm','ihm'):
        return confirm_ami(folder,channel,'nemo')
    rows=[json.loads(s) for s in (folder/'audio.jsonl').read_text().splitlines()]
    roster={r['session']:r for r in json.loads((ROOT/'data/nemotron-eval'/('mhm.json' if channel=='nsf-mhm' else 'manifest.json')).read_text()) if r['condition']==channel}
    assert len(rows)==len(roster)==(160 if channel.startswith('nsf-') else 20)
    assert {p.stem for p in (folder/'rttm').glob('*.rttm')}==set(roster)
    for r in rows:
        p=Path(r['audio_filepath'])
        verified=roster[p.stem]
        assert p.resolve()==Path(verified['file']).resolve()
        assert Path(r['rttm_filepath']).resolve()==Path(verified['ref']).resolve()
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
    channel=nemo_datasets[section]
    primary='nemo-sdm-tiled' if (channel,latency)==('sdm','30.4') else f'nemo-{channel}-{latency}'
    if channel:
        evaluate('nemotron',section,latency+' s',metrics,primary,f'nemo-independent-{channel}-{latency}',
                 lambda d:confirm_nemo(d,channel))
    else:
        for k,t in metrics.items():
            add('nemotron',section,latency+' s',k,t,None,'NOT_EVALUATED','')
ls=OUT/'ls-ami-main'
assert len(list(ls.glob('*.h5')))==16
add('lseend','AMI eval','mixed headsets, 8 kHz, no median filter','DER_percent',20.76,
    json.loads((ls/'score.json').read_text())['DER_percent'],'SCORE_MISMATCH',ls.name,
    notes='Author demo RTTM exact. Paper-era vs current logits exact on IS1009a. Cause of full-set difference unconfirmed.')
for condition,target,path,second in [('AMI SDM',14.0,'diarizen-gpu-batch4-sdm','diarizen-independent-sdm-3'),
                                     ('AliMeeting test',12.5,'diarizen-alimeeting',''),
                                     ('AISHELL-4 test',9.8,'diarizen-aishell4','')]:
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
        return float(data[0])
    score=read_dscore(path)
    independent=read_dscore(second)
    status='NOT_EVALUATED' if score is None else ('SCORE_MISMATCH' if abs(score-target)>.1 else
            'FULLY_REPRODUCED' if independent is not None and abs(independent-target)<=.1 else 'AWAITING_INDEPENDENT_RUN')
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
for dataset,cond,metrics,why,path in [
    ('RSL2019 test','6M, 80 recordings',{'MAE_deg':11.63,'Acc10_percent':82.31},'Missing authors’ evaluated frame and channel mapping.','phase-example-geometry.npz'),
    ('LOCATA dev+eval','6M, NAO first 8, tasks 1+2',{'MAE_deg':7.44,'Acc10_percent':86.96},'Released corpus has 16+15 recordings, paper uses 16+14. Population and multi-source frame rule unconfirmed.','phase-locata')]:
    for metric,target in metrics.items():add('phasecoder',dataset,cond,metric,target,None,'BLOCKED',path,notes=why)
for metric,target in [('SDR_dB',15.8),('SI_SDR_dB',15.0),('PESQ',3.38),('eSTOI',.865)]:
    add('arraydps','SMS-WSJ test_eval92','ArrayDPS-A, mics 1/3/5, 1332 mixtures',metric,target,None,
        'BLOCKED','arraydps-prior.pt',notes='Missing complete WSJ0 si_et_20 source audio or SMS-WSJ observation/early/tail.')
for metric,target in [('content_accuracy',73.0),('emotion_accuracy',47.6),('gender_accuracy',95.5),('ROUGE-L',41.4)]:
    add('dixtral','NSF-QA eval','far-field, QA fine-tuned',metric,target,None,'BLOCKED' if metric!='ROUGE-L' else 'NOT_EVALUATED',
        'dixtral-example-2',notes='Public eval question counts differ from Table 1. compute_qa_metrics exports answers without the published judge. Summary references cover 379 speakers.')
for corpus,target in [('AISHELL-4',(14.84,15.83,.99)),('AliMeeting',(24.86,22.17,-2.69)),('Podcast',(5.97,7.37,1.40)),('Movies',(6.36,12.76,6.40))]:
    for metric,t in zip(('CER_percent','cpCER_percent','delta_cp_pp'),target):
        add('moss',corpus,'0.9B, paper v7 Table 2',metric,t,None,'BLOCKED' if corpus in ('Podcast','Movies') else 'NOT_EVALUATED','moss-example.json',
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
        add('dicow',corpus,condition+' tcpWER, 5 s collar','tcpWER_percent',t,None,'NOT_EVALUATED','dicow-example',
            notes='Training repository beam=5 CTC=0.2. Demo outputs are ineligible.')
dest=BASE/'evidence/results.csv'
with dest.open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n');w.writeheader();w.writerows(rows)
print(len(rows),'metric rows')
