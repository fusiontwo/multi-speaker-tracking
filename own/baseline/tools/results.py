"""Assemble results from raw-run evidence and refuse incomplete split comparisons."""
import argparse
import csv
import fcntl
from functools import lru_cache
import hashlib
import json
import math
import re
import struct
from pathlib import Path
from tempfile import NamedTemporaryFile
from diarization_score_files import community_score_file, diarizen_score_file, verify_nemo_logged_score
from diagnostic_results import export as export_diagnostics
from publish_protocol_audit import build as publish_protocol, dicow_official_evidence
from master_evaluation import evaluate as master_units, representative_table

BASE=Path(__file__).resolve().parents[1]
ROOT=(BASE/'.artifacts').resolve()
OUT=ROOT/'outputs'
HUB=json.loads((BASE/'locks/hub.json').read_text())
SOURCES=json.loads((BASE/'locks/sources.json').read_text())
AMI=json.loads((BASE/'evidence/inputs/ami-recordings.json').read_text())
NEMO_PAPER=json.loads((BASE/'evidence/inputs/nemo-paper-table1.json').read_text())
models=('community','diarizen','dicow','nemotron','lseend','moss','spatex','dixtral','phasecoder','arraydps')
parser=argparse.ArgumentParser()
parser.add_argument('--model',choices=models,action='append',help='Revalidate only this model and retain the other current-rebuild measurements.')
args=parser.parse_args()
publication_lock=(ROOT/'metrics-publish.lock').open('a')
fcntl.flock(publication_lock,fcntl.LOCK_EX)
rows=[]

def selected(model,conditions):
    return conditions if not args.model or model in args.model else ()

@lru_cache(maxsize=None)
def file_hash(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()

def registered_tolerance(model,metric):
    if metric.startswith('DER_') or metric in (
        'tcpWER_percent','cpWER_percent','CER_percent','cpCER_percent','delta_cp_pp','Acc10_percent','SCA_percent',
        'content_accuracy','emotion_accuracy','gender_accuracy','ROUGE-L','MAE_deg','DOA_drift_deg',
        'reference_scale_invariant_signal_noise_ratio_i','reference_signal_noise_ratio_i','Figure2_reference_SI_SNRi_dB'):
        return .10
    if metric=='speaker_count_MAE' or metric=='stoi':
        return .01
    if model=='arraydps':
        return .01 if metric.startswith(('PESQ','eSTOI')) else .10
    return None

def add(model,dataset,condition,metric,target,actual,status,evidence,independent='',notes='',independent_value=None,checkpoint=None):
    if model=='nemotron':
        latency=condition.split()[0]
        source='NVIDIA model card, per-dataset speaker counting or speaker-count subgroup.'
        if metric=='DER_percent':
            if latency in NEMO_PAPER['paper_targets']:
                assert target==NEMO_PAPER['paper_targets'][latency][dataset]
                source='Original paper Table 1 and NVIDIA model card.'
            else:
                assert latency=='0.64' and target==NEMO_PAPER['additional_release_card_DER'][dataset]
                source='NVIDIA model card, additional 0.64 s latency.'
        notes=' '.join(filter(None,(source,notes)))
    direct = {'lseend': 'lseend/ami.ckpt', 'arraydps': 'arraydps/model_ckpt.pt'}
    if model in direct:
        ckpt = json.loads((BASE/'locks/direct.json').read_text())[direct[model]]['sha256']
    else:
        ckpt = HUB[model]['revision'] if model in HUB else SOURCES[model]['commit']
    tolerance=registered_tolerance(model,metric)
    def within(value):
        return None if tolerance is None or value is None else abs(value-target)<=tolerance
    rows.append(dict(model=model,checkpoint=checkpoint or ckpt,dataset=dataset,condition=condition,metric=metric,
        published=target,observed=actual,delta=None if actual is None else actual-target,status=status,
        evidence=evidence,independent=independent,independent_observed=independent_value,
        independent_minus_published=None if independent_value is None else independent_value-target,
        independent_minus_first=None if independent_value is None or actual is None else independent_value-actual,
        absolute_tolerance=tolerance,first_within_tolerance=within(actual),independent_within_tolerance=within(independent_value),
        notes=notes))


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
            assert file_hash(folder/row.get('observation_file',row['uri']+'.rttm'))==row['output_sha256']


def evaluate(model,dataset,condition,expected,run,repeat,validate,protocol_note='',information='',rescored=None):
    folder=OUT/run
    second=OUT/repeat if repeat else None
    raw,rep={},{}
    for dest,table in ((folder,raw),(second,rep)):
        if dest and (dest/'score.json').is_file():
            path=dest/'score.json'
            if model=='community':
                path=community_score_file(dest)
                if path is None:continue
            validate(dest)
            table.update(json.loads(path.read_text()))
            if rescored:
                table.update(rescored[dest.name])
    # DER, SCA and MAE are also printed on the release evaluation card.
    passed=lambda table: all(abs(table[k]-v)<= (0.01 if k=='speaker_count_MAE' else 0.10) for k,v in expected.items())
    outcome='AWAITING_PRIMARY_RUN' if rep else 'NOT_EVALUATED'
    if raw:
        outcome='SCORE_MISMATCH' if not passed(raw) else 'AWAITING_INDEPENDENT_RUN'
        if rep:
            if model=='nemotron':
                cmds=[json.loads((p/'command.json').read_text()) for p in (folder,second)]
                assert cmds[0][0]!=cmds[1][0]
            else:
                for folder_name,env_name in [(folder.name,model),(second.name,model+'-independent')]:
                    assert (ROOT/'env'/env_name/'pyvenv.cfg').is_file()
                    protocol=json.loads((OUT/folder_name/'protocol.json').read_text())
                    assert Path(protocol['python']) == ROOT/'env'/env_name/'bin/python'
                    assert protocol['source_commit'] == SOURCES['community']['commit']
            if passed(raw):
                outcome='FULLY_REPRODUCED' if passed(rep) else 'INDEPENDENT_MISMATCH'
    if raw and protocol_note:outcome='PROTOCOL_UNVERIFIED'
    for k,t in expected.items():
        add(model,dataset,condition,k,t,raw.get(k),outcome,run if raw else '',repeat if rep else '',notes=protocol_note or information,independent_value=rep.get(k))


ramc_reference_note = ('The publisher RTTM contains G00000000 in all 43 two-participant conversations. '
                       'The model authors’ treatment of the placeholder is unverified.')


@lru_cache(maxsize=1)
def ramc_two_participant():
    """PROTOCOL.md "RAMC reference definition": stored runs scored against the publisher RTTM without G00000000."""
    proof=BASE/'evidence/inputs/ramc-official-reference-definition.json'
    scored=BASE/'evidence/inputs/ramc-two-participant-rescore.json'
    if not (proof.is_file() and scored.is_file()):
        return {}
    definition=json.loads(proof.read_bytes())
    frames=definition['pyannote_benchmark_protocol']['regions']
    assert definition['pyannote_benchmark_protocol']['files']==43 and frames['all']['frames']>16_000_000
    assert frames['all']['disagree_B']==0 and frames['inside [+]']['disagree_C']==frames['inside [+]']['frames']>0
    assert frames['inside other placeholder rows']['disagree_A']==frames['inside other placeholder rows']['frames']>0
    tables=definition['but_result_tables']['tables']
    assert len(tables)==5 and all(t['files']==43 and t['max_abs_difference_to_scored_participant_rttm_s']<.1
                                  and min(t['max_abs_difference_s'][k] for k in 'AC')>240 for t in tables.values())
    record=json.loads(scored.read_bytes())
    assert record['reference']['definition_sha256']==file_hash(proof)
    assert record['reference']['sha256']==file_hash(ROOT/'data/ramc-speaker-reference/rttm')
    assert record['tool_sha256']==file_hash(BASE/'tools/ramc_two_participant_rescore.py')
    scores={}
    for name,run in record['runs'].items():
        data=sorted(json.loads((OUT/name/'recordings.json').read_bytes()),key=lambda r:r['uri'])
        assert run['recordings']==len(data)==43
        assert run['system_rttm_sha256']==hashlib.sha256(''.join(r['output_sha256'] for r in data).encode()).hexdigest()
        if 'scores' in run:  # Community-1: the RTTM written by the official benchmark, benchmark UEM
            scores[name]=run['scores']['benchmark_rttm:participants']['DER_percent']
        else:  # DiariZen: official dscore line without a UEM
            assert file_hash(OUT/run['score_file'])==run['score_sha256']
            scores[name]=run['DER_percent']
    return scores


def ramc_unverified_note(participants):
    return ('RAMC reference definition unverified (audit remediation 2026-11-28). Scored against the dataset publisher RTTM, the '
            "corpus's own annotation, which keeps the placeholder G00000000. Not counted: against the two participants only "
            '(publisher RTTM without G00000000) the same outputs score '+', '.join(f'{v:.5f}%' for v in participants)+' (A, B). '
            "That definition was registered after both references' scores were known (PROTOCOL.md \"RAMC reference definition\"). "
            'Its support, frame targets in aplaquet/IS2024-powerset-calibration (2024) and five BUT DiaPer result tables, comes '
            'from neither evaluated release, so the link to this release is inferred. Author confirmation is requested '
            '(research_baseline/AUTHOR_REQUESTS.md).')


def ramc_scored_note(publisher,scores):
    return ('Scored against the two participants of each conversation, the publisher RTTM without its placeholder G00000000: '
            'the published frame targets of pyannote’s RAMC.SpeakerDiarization.Benchmark protocol and the per-file reference time '
            'of five BUT result tables equal this reference (evidence/inputs/ramc-official-reference-definition.json). '
            'The reference was identified from these author-published artifacts, not from a statement in the release. '
            'With the placeholder kept, the same outputs score '+', '.join(f'{v:.5f}%' for v in publisher)+'.')


@lru_cache(maxsize=1)
def voxconverse_input_note():
    proof = BASE/'evidence/inputs/voxconverse-original-pcm.json'
    if not proof.is_file():
        return 'Publisher WAV comparison for the lossless inference inputs is pending.'
    origin = json.loads(proof.read_text())
    corpus = ROOT/'data/voxconverse'
    inputs = {r['uid']:r for r in json.loads((corpus/'manifest.json').read_text())}
    assert origin['archive_md5']=='834558bbd9b1ffd2d4893181556ceddd'
    assert origin['files']==len(inputs)==232 and inputs.keys()==origin['recordings'].keys()
    for uid,record in origin['recordings'].items():
        assert record['inference_flac_sha256']==inputs[uid]['lossless_sha256']
        assert record['original_pcm_sha256']==record['inference_pcm_sha256'] and record['different_sample_values']==0
    return ''

def validate_alimeeting_channel1(folder):
    """PROTOCOL.md "Community-1 AliMeeting input channel": original eight-channel recordings, database.yml channel 1."""
    import yaml
    proof=json.loads((BASE/'evidence/inputs/community-benchmark-protocol-first-divergence.json').read_bytes())['alimeeting_channel_identification']
    best=[excerpt['best_candidate'] for part in ('four_meetings_two_excerpts_all_channels','remaining_meetings_first_excerpt_channels_0_1_and_mean')
          for meeting in proof[part]['meetings'].values() for excerpt in meeting['excerpts'].values()]
    assert len(best)>=20 and set(best)=={'channel_index_1'}
    assert sum(len(proof[part]['meetings']) for part in ('four_meetings_two_excerpts_all_channels','remaining_meetings_first_excerpt_channels_0_1_and_mean'))==20
    files=json.loads((ROOT/'data/alimeeting/manifest.json').read_text())['files']
    hashes={Path(r['file']).stem:r['original_wav_sha256'] for r in files if r['channels']==8}
    protocol=json.loads((folder/'protocol.json').read_text())
    declared=yaml.safe_load((folder/'protocol/database.yml').read_text())['Protocols']['Evalalimeeting']['SpeakerDiarization']['Benchmark']['test']
    assert declared['channel']==protocol['audio_channel']==1 and not protocol['pilot'] and protocol['mode']=='alimeeting'
    records=json.loads((folder/'recordings.json').read_text())
    assert len(records)==len(hashes)==20 and {r['uri'] for r in records}==set(hashes)
    for r in records:
        assert r['input_sha256']==hashes[r['uri']] and r['audio_channel']==1
        assert Path(r['source'])==ROOT/'data/alimeeting-far-8ch'/(r['uri']+'.wav') and file_hash(Path(r['source']))==r['input_sha256']
        assert file_hash(folder/r['observation_file'])==r['output_sha256']


def validate_ava_excerpts(folder):
    """AVA-AVD excerpts cut from the original videos by container timestamps; all 54 reproduce the authors' benchmark posteriors."""
    proof=json.loads((BASE/'evidence/inputs/ava-avd-benchmark-excerpts.json').read_bytes())
    assert proof['verification']['files']==proof['verification']['files_matching']==54
    files=json.loads((ROOT/'data/ava-avd/benchmark-excerpts/manifest.json').read_text())
    hashes={r['uid']:r['sha256'] for r in files}
    assert hashes=={uid:row['sha256'] for uid,row in proof['excerpts'].items()}
    protocol=json.loads((folder/'protocol.json').read_text())
    assert protocol['mode']=='ava' and protocol.get('ava_excerpts') is True and not protocol['pilot']
    assert protocol['uem_sha256']==proof['uem_sha256']
    records=json.loads((folder/'recordings.json').read_text())
    assert len(records)==len(hashes)==54 and {r['uri'] for r in records}==set(hashes)
    for r in records:
        assert r['input_sha256']==hashes[r['uri']]
        assert Path(r['source'])==ROOT/'data/ava-avd/benchmark-excerpts'/(r['uri']+'.wav') and file_hash(Path(r['source']))==r['input_sha256']
        assert file_hash(folder/r['observation_file'])==r['output_sha256']


def community_unit(channel, dataset, condition, target, legacy, validate):
    first = 'community-benchmark-' + channel
    second = 'community-benchmark-independent-' + channel
    if channel=='ava' and community_score_file(OUT/(first+'-excerpts')):
        earlier=[json.loads(path.read_text())['DER_percent'] for path in map(community_score_file,(OUT/first,OUT/second)) if path]
        evaluate('community',dataset,condition,{'DER_percent':target},first+'-excerpts',
                 second+'-excerpts' if community_score_file(OUT/(second+'-excerpts')) else None,validate_ava_excerpts,
                 information=('Input: 5-minute excerpts cut from the original AVA videos by container timestamps (ffmpeg -ss and -t after -i), '
                              "the rule that reproduces the authors' published benchmark posteriors on all 54 excerpts "
                              '(evidence/inputs/ava-avd-benchmark-excerpts.json). The earlier runs on sample-index windows scored '
                              +', '.join(f'{v:.5f}%' for v in earlier)+'.'))
        return
    if channel=='alimeeting' and community_score_file(OUT/(first+'-channel1')):
        earlier=[json.loads(path.read_text())['DER_percent'] for path in map(community_score_file,(OUT/first,OUT/second)) if path]
        evaluate('community',dataset,condition,{'DER_percent':target},first+'-channel1',
                 second+'-channel1' if community_score_file(OUT/(second+'-channel1')) else None,validate_alimeeting_channel1,
                 information=('Input: channel index 1 of the original eight-channel recordings through the database.yml channel key, the only '
                              "channel that reproduces the authors' published benchmark posteriors (20 of 20 meetings; "
                              'evidence/inputs/community-benchmark-protocol-first-divergence.json). The earlier runs on channel index 0 scored '
                              +', '.join(f'{v:.5f}%' for v in earlier)+'.'))
        return
    if community_score_file(OUT/first) or community_score_file(OUT/second):
        note = ramc_reference_note if channel=='ramc' else voxconverse_input_note() if channel=='voxconverse' else ''
        scores = ramc_two_participant() if channel=='ramc' else {}
        if first in scores and second in scores:
            # Audit remediation 2026-11-28 (audit/machinery/FINDINGS.md M1, audit/diarization/FINDINGS.md M2): the two-participant
            # reference was chosen after the scores were known and its link to this release is inferred, so the publisher RTTM
            # (the dataset's own annotation) is scored and the condition stays unverified until the authors confirm a definition.
            evaluate('community',dataset,condition,{'DER_percent':target},first,second,validate,
                     protocol_note=ramc_unverified_note([scores[first],scores[second]]))
            return
        evaluate('community',dataset,condition,{'DER_percent':target},first,second,validate,note)
        return
    control = OUT/legacy/'score-hungarian-rttm.json'
    value = None
    if control.is_file():
        validate(OUT/legacy)
        record = json.loads(control.read_text())
        assert record['scorer'] == 'DiarizationErrorRate'
        value = record['DER_percent']
    if channel == 'aishell4':
        add('community',dataset,condition,'DER_percent',target,None,'NOT_EVALUATED','',
            notes='Native microphone 1 benchmark. Archived eight-channel downmix is a different input condition.')
        return
    add('community',dataset,condition,'DER_percent',target,value,
        'AWAITING_NATIVE_BENCHMARK' if value is not None else 'NOT_EVALUATED',
        str(control.relative_to(OUT)) if value is not None else '',
        notes='Prior raw inference scored on serialized RTTM. Acceptance requires official benchmark on in-memory Annotation.')

for channel,reference in selected('community',[('sdm',19.9),('ihm',17.0)]):
    community_unit(channel,'AMI test',channel,reference,'community-'+channel,
                   lambda d:confirm_ami(d,channel,'community'))
for channel,dataset,ref,expected_n in selected('community',[('aishell4','AISHELL-4 test',11.7,20),('alimeeting','AliMeeting test channel 1',20.3,20),
                                     ('voxconverse','VoxConverse v0.3 test',11.2,232),('msdwild','MSDWild few.val',22.8,490),
                                     ('ramc','RAMC test',20.8,43),('ava','AVA-AVD test',44.6,54)]):
    def validate_records(folder):
        records=json.loads((folder/'recordings.json').read_text())
        if channel=='aishell4':
            lock=json.loads((BASE/'locks/aishell4.json').read_text())
            paths={Path(r['rfilename']).stem:ROOT/'data/aishell4'/r['rfilename'] for r in lock['files'] if r['rfilename'].endswith('.flac')}
            hashes={Path(r['rfilename']).stem:r['lfs']['sha256'] for r in lock['files'] if r['rfilename'].endswith('.flac')}
        elif channel=='alimeeting':
            files=json.loads((ROOT/'data/alimeeting/manifest.json').read_text())['files']
            paths={Path(r['file']).stem:ROOT/'data/alimeeting'/r['file'] for r in files if r['channels']==8}
            hashes={uid:file_hash(path) for uid,path in paths.items()}
        elif channel=='voxconverse':
            files=json.loads((ROOT/'data/voxconverse/manifest.json').read_text())
            hashes={r['uid']:r['lossless_sha256'] for r in files}
            wavs=json.loads((BASE/'evidence/inputs/voxconverse-original-pcm.json').read_text())['recordings']
            assert hashes.keys()==wavs.keys()
            for r in records:
                uid=r['uri']
                assert hashes[uid]==wavs[uid]['inference_flac_sha256']
                if r['input_sha256']==wavs[uid]['original_wav_sha256']:
                    hashes[uid]=wavs[uid]['original_wav_sha256']
                    assert file_hash(ROOT/'data/voxconverse/published-wav'/(uid+'.wav')) == hashes[uid]
        else:
            corpus=ROOT/'data/ava-avd/fixed-window' if channel=='ava' else ROOT/'data/diarization-benchmarks'/channel
            files=json.loads((corpus/'manifest.json').read_text())
            hashes={r['uid']:r['sha256'] for r in files}
        assert len(records)==len(hashes)==expected_n and {r['uri'] for r in records}==set(hashes)
        for r in records:
            assert r['input_sha256']==hashes[r['uri']]
            assert file_hash(folder/r.get('observation_file',r['uri']+'.rttm'))==r['output_sha256']
    run='community-aishell4-preload' if channel=='aishell4' else 'community-'+channel
    condition = 'microphone 1, collar 0, overlap included' if channel=='aishell4' else 'collar 0, overlap included'
    community_unit(channel,dataset,condition,ref,run,validate_records)
for dataset, ref, evidence, note in selected('community',[
    ('CALLHOME Part 2',26.7,'evidence/inputs/callhome/origin.json','250 official test IDs and speaker counts verified. NIST excerpt audio unavailable.'),
    ('DIHARD 3 full',20.2,'evidence/ACCESS.md','Full LDC2022S14 evaluation audio unavailable.'),
    ('Ego4D dev',46.8,'evidence/inputs/community-repere-ego4d-protocols.json','All 50 official v1 validation IDs agree with the authors in order. Licensed clips and av_val.json unavailable.'),
    ('REPERE phase2',8.9,'evidence/inputs/community-repere-ego4d-protocols.json','61 legacy scored programs, 62 in the original plugin. One exact duplicated 9.55 s speaker interval. Original broadcast audio and final Community-1 annotations unverified.')]):
    add('community',dataset,'collar 0, overlap included','DER_percent',ref,None,'BLOCKED',evidence,notes=note)
# The pinned evaluation card also lists full-set speaker counting metrics.
nemo_datasets={'DIHARD III':None,'CALLHOME-Part2':None,'AliMeeting Test Near':'ali-near',
               'AliMeeting Test Far':'ali-far','AMI Test MHM':'ihm','AMI Test SDM':'sdm',
               'NOTSOFAR1 MHM':'nsf-mhm','NOTSOFAR1 SC':'nsf-sc'}
def confirm_nemo(folder,channel):
    verify_nemo_logged_score(folder,(ROOT/'logs'/(folder.name+'.log')).read_text())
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
section=''
for line in selected('nemotron',(ROOT/'models/nemotron/README.md').read_text().splitlines()):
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
        repeat=f'nemo-independent-{channel}-{latency}'
        if (channel,latency)==('nsf-mhm','30.4'):repeat+='-tiled'
        note = {
            'nsf-mhm': 'The 160 session IDs and references are verified. The input uses 80 unique locally averaged headset waveforms. The NVIDIA mixing recipe and session-to-waveform mapping are unverified; see evidence/inputs/nemo-nsf-mhm-protocol.json.',
        }.get(channel,'')
        # The model card defines this input: "AliMeeting Test Near ... 20 ... Meetings, mix of headset microphones".
        described = ('Input as described on the model card ("Meetings, mix of headset microphones", 20 recordings): equal-weight mean of '
                     "each meeting's headset channels from the recording start; eight meetings have unequal channel lengths and the shorter "
                     'channels are zero-padded at the unannotated tail. The authors publish no mixing script or mix bytes. DER agrees '
                     'within 0.008 points at all four latencies.') if channel=='ali-near' else ''
        official=[f'nemo-official-{stack}-{channel}-{latency}' for stack in ('cu13','cu12')]
        if (OUT/official[0]/'score.json').is_file():
            # PROTOCOL.md "Nemotron official dependency stack": the release's pinned stacks are the scored pair.
            for folder,stack,version in zip(official,('cu13','cu12'),('2.12.0+cu132','2.11.0+cu129')):
                if (OUT/folder/'score.json').is_file():
                    argv=json.loads((OUT/folder/'command.json').read_text())
                    environment=ROOT/'env'/f'nemotron-official-{stack}'
                    assert Path(argv[0])==environment/'bin/python'
                    frozen=(environment/'freeze.txt').read_text().splitlines()
                    assert f'torch=={version}' in frozen and any(line.startswith('nemo-toolkit') for line in frozen)
            earlier=json.loads((OUT/primary/'score.json').read_text()) if (OUT/primary/'score.json').is_file() else None
            stack_note=('Scored pair: the release\'s pinned stacks (torch 2.12.0+cu132 and 2.11.0+cu129, Python 3.13), same official script, '
                        'arguments, checkpoint and inputs.'
                        +(f" The earlier torch 2.8.0+cu128 runs gave DER {earlier['DER_percent']:.4f}%, SCA {earlier['SCA_percent']:.2f}, "
                          f"MAE {earlier['speaker_count_MAE']:.4f}." if earlier else ''))
            evaluate('nemotron',section,latency+' s',metrics,official[0],official[1] if (OUT/official[1]/'score.json').is_file() else None,
                     lambda d:confirm_nemo(d,channel),note,' '.join(filter(None,(stack_note,described))))
            continue
        legacy_stack='Measured on torch 2.8.0+cu128, not on the release\'s pinned stack; the official-stack re-run is pending.'
        evaluate('nemotron',section,latency+' s',metrics,primary,repeat,
                 lambda d:confirm_nemo(d,channel),note,' '.join(filter(None,(described,legacy_stack))))
    else:
        for k,t in metrics.items():
            add('nemotron',section,latency+' s',k,t,None,'BLOCKED','',notes='Complete licensed evaluation audio unavailable in this workspace.')
def lseend_native_score(folder,split,count,environment):
    if not (folder/'score.json').is_file():
        return None
    result=json.loads((folder/'score.json').read_text())
    config=json.loads((folder/'configuration.json').read_text())
    roster=json.loads((folder/'recordings.json').read_text())
    assert config['python']==str(ROOT/'env'/environment/'bin/python')
    assert config['split']==split and not config['pilot'] and not result['pilot']
    assert config['checkpoint_sha256']==json.loads((BASE/'locks/direct.json').read_text())['lseend/ami.ckpt']['sha256']
    assert config['source_commit']==SOURCES['lseend']['commit'] and config['lightning_version']=='1.8.2'
    assert file_hash(BASE/'patches/lseend-real-checkpoint.patch')==config['patch_sha256']
    assert result['records']==len(roster)==len(list(folder.glob('*.h5')))==count
    dataset=ROOT/('data/ami-dev' if split=='dev' else 'data/ami')
    expected={r['session']:r for r in json.loads((dataset/'manifest.json').read_text()) if r['channel']=='ihm'}
    assert {r['uid'] for r in roster}==set(expected)
    for r in roster:
        item=expected[r['uid']]
        assert r['raw_sha256']==item['sha256']==file_hash((dataset/item['file']).resolve())
        assert file_hash(folder/r['native_npy'])==r['native_npy_sha256']
        assert file_hash(folder/(r['uid']+'.h5'))==r['h5_sha256']
    totals=result['components']
    ratio=sum(totals[k] for k in ('false alarm','confusion','missed detection'))/totals['total']
    # The released scorer divides float32 frame counts, then converts the result to a Python float.
    assert result['DER_percent']==100*struct.unpack('f',struct.pack('f',ratio))[0]
    return result['DER_percent']


def lseend_frame_metric(folder,split,count,role):
    """DER printed by the unmodified official Lightning test program (labels at the 100 ms model frame rate).

    The run log must contain the value, and tools/lseend_frame_rescore.py must recompute the same
    value from the stored official logits with the official loss functions.
    """
    record=BASE/'evidence/inputs'/f'lseend-frame-rescore-{split}-{role}.json'
    if not record.is_file() or not (folder/'score.json').is_file():
        return None,None
    data=json.loads(record.read_text())
    assert Path(data['run']).resolve()==folder.resolve() and data['recordings']==count
    printed=re.search(r"'test/preliminary_DER': ([0-9.eE+-]+)",(ROOT/'logs'/(folder.name+'.log')).read_text())
    assert printed and abs(float(printed.group(1))-data['lightning_test_epoch_end']['preliminary_DER'])<1e-9
    return 100*float(printed.group(1)),data['summary']


lseend_official_note=('Official scorer (audit remediation 2026-11-28, audit/diarization/FINDINGS.md C1): the released metrics.py, the '
    '"4. Evaluation" step of the LS-EEND README, which states that AMI is scored without collar and without median filtering. It scores '
    'the saved predictions against 10 ms labels; the first author states in FS-EEND issue #5 (2023-10-26) that "the finally reported '
    'DER is computed from the saved preds via metrics.py". Intermediate metric, not official and not scored: the Lightning test step\'s '
    'test/preliminary_DER on 100 ms model frames gives {frame}% (A) and {frame_b}% (B). An earlier entry counted that number '
    'because it matched the paper; it was adopted after the results were known and is withdrawn. Resampling: the registered '
    'ffmpeg soxr conversion (the upstream EEND SoX conversion gives {sox}% with the 100 ms metric).')
for split,label,prior,count,target in selected('lseend',[('test','eval','ls-ami-main',16,20.76),('dev','dev','ls-ami-dev',18,20.97)]):
    folder=OUT/('lseend-native-'+split)
    repeat=OUT/('lseend-native-independent-'+split)
    legacy=lseend_native_score(folder,split,count,'lseend')            # official metrics.py, installation A
    legacy_repeat=lseend_native_score(repeat,split,count,'lseend-independent')   # official metrics.py, installation B
    frame,summary=lseend_frame_metric(folder,split,count,'primary') if legacy is not None else (None,None)
    frame_b,_=lseend_frame_metric(repeat,split,count,'independent') if legacy_repeat is not None else (None,None)
    if legacy is None:
        status,note='NOT_EVALUATED',''
    else:
        if summary:  # the independent re-scorer reproduces the official metrics.py value
            assert abs(summary['A_raw_ref10ms']['DER']-legacy)<1e-4
        inside=lambda v: v is not None and abs(v-target)<=0.10
        status=('SCORE_MISMATCH' if not inside(legacy) else 'AWAITING_INDEPENDENT_RUN' if legacy_repeat is None
                else 'FULLY_REPRODUCED' if inside(legacy_repeat) else 'INDEPENDENT_MISMATCH')
        control=json.loads((BASE/'evidence/inputs'/f'lseend-frame-rescore-{split}-upstream-sox.json').read_text())
        note=lseend_official_note.format(frame='-' if frame is None else f'{frame:.5f}', frame_b='-' if frame_b is None else f'{frame_b:.5f}',
                                         sox=f"{100*control['lightning_preliminary_DER']:.5f}")
    add('lseend','AMI '+label,'mixed headsets, 8 kHz, no median filter','DER_percent',target,legacy,status,folder.name,
        repeat.name if legacy_repeat is not None else '',notes=note,independent_value=legacy_repeat)
def lseend_sad_score(folder,raw,count,split,environment=None):
    if not (folder/'score.json').is_file():
        return None
    record=json.loads((folder/'score.json').read_text())
    expected=set((ROOT/'src/ami/lists'/(split+'.meetings.txt')).read_text().split())
    assert record['recordings']==len(record['inputs'])==len(expected)==count
    assert {r['uid'] for r in record['inputs']}==expected and Path(record['raw_run']).resolve()==raw
    if environment:
        assert lseend_native_score(raw,split,count,environment) is not None
        assert record['python']==str(ROOT/'env'/environment/'bin/python')
        native={r['uid']:r for r in json.loads((raw/'recordings.json').read_text())}
    for row in record['inputs']:
        uid=row['uid']
        assert row['posterior_sha256']==file_hash(raw/(uid+'.h5'))
        assert row['output_sha256']==file_hash(folder/(uid+'.h5'))
        if environment:
            assert row['raw_sha256']==native[uid]['raw_sha256'] and row['inference_wav_sha256']==native[uid]['pcm_8k_wav_sha256']
    return record['DER_percent']


for split,run,count,target in selected('lseend',[('test','ls-ami-main',16,16.66),('dev','ls-ami-dev',18,16.74)]):
    raw_primary=OUT/('lseend-native-'+split)
    folder=OUT/(raw_primary.name+'-oracle-sad')
    raw_repeat=OUT/('lseend-native-independent-'+split)
    repeat=OUT/(raw_repeat.name+'-oracle-sad')
    legacy=lseend_sad_score(folder,raw_primary,count,split,'lseend')                       # released metrics.py, A
    legacy_repeat=lseend_sad_score(repeat,raw_repeat,count,split,'lseend-independent')     # released metrics.py, B
    composed=composed_b=None
    if legacy is not None:
        _,summary=lseend_frame_metric(raw_primary,split,count,'primary')
        if summary:
            assert abs(summary['A_sad_ref10ms']['DER']-legacy)<1e-4
            composed=summary['B_sad_ref100ms']['DER']
    if legacy_repeat is not None:
        _,summary_repeat=lseend_frame_metric(raw_repeat,split,count,'independent')
        if summary_repeat:
            composed_b=summary_repeat['B_sad_ref100ms']['DER']
    inside=lambda v: v is not None and abs(v-target)<=0.10
    status=('NOT_EVALUATED' if legacy is None else 'SCORE_MISMATCH' if not inside(legacy) else 'AWAITING_INDEPENDENT_RUN'
            if legacy_repeat is None else 'FULLY_REPRODUCED' if inside(legacy_repeat) else 'INDEPENDENT_MISMATCH')
    note='' if legacy is None else (
        "Table VII oracle SAD. Official scorer: the released metrics.py on the oracle-SAD decisions, 10 ms labels (audit remediation "
        "2026-11-28, audit/diarization/FINDINGS.md C1). The decisions come from the release's sad_post_process.py with the local "
        "load-compatibility patch (label = label[::subsampling], sad_post_process.py:61), which changes the label resolution the SAD "
        "function sees; this condition is therefore not an unmodified official run either way. Withdrawn, not scored: a 100 ms count "
        "composed from official functions gives "+('-' if composed is None else f'{composed:.5f}')+'% (A) and '
        +('-' if composed_b is None else f'{composed_b:.5f}')+'% (B); it was adopted after the results were known.')
    add('lseend','AMI '+split,'mixed headsets, 8 kHz, oracle SAD','DER_percent',target,legacy,
        status,folder.name,repeat.name if legacy_repeat is not None else '',independent_value=legacy_repeat,notes=note)
for unit in selected('lseend', json.loads((BASE/'evidence/inputs/lseend-real-paper-targets.json').read_text())['units']):
    digest=json.loads((BASE/'locks/direct.json').read_text())['lseend/'+unit['checkpoint']]['sha256']
    reason = {'dih3.ckpt':'The public LDC sample provides one of 259 evaluation recordings.',
              'dih2.ckpt':'The 194-recording single-channel test requires both LDC2022S06 and LDC2022S07.',
              'ch.ckpt':'The 250 evaluation IDs and reference speaker counts are verified; NIST excerpt audio unavailable.'}[unit['checkpoint']]
    for metric,target in unit['metrics'].items():
        add('lseend',unit['dataset'],unit['condition'],metric,target,None,'BLOCKED','',checkpoint=digest,
            notes='Paper Table '+unit['table']+'. '+reason)
simulated_ckpt=json.loads((BASE/'locks/direct.json').read_text())['lseend/simu_1-8spk.ckpt']['sha256']
for speakers,target in selected('lseend',enumerate([0.34,2.84,6.25,8.34,11.26,15.36,19.53,23.35],start=1)):
    add('lseend',f'Sim{speakers}spk test','500 mixtures, 8 kHz, 0.25 s collar, median filter',
        'DER_percent',target,None,'BLOCKED','',checkpoint=simulated_ckpt,
        notes='Released simulation checkpoint verified. No 500-mixture roster, source offsets and gains, '
              'or complete author evaluation waves; telephone sources require licensed Switchboard/SRE releases.'
              + (' Two published four-speaker WAV/RTTM examples yielded 1.02119% DER in both native test runs '
                 '(evidence/inputs/lseend-simulation-two-examples.json).' if speakers==4 else ''))
diarizen_sets=[('AMI SDM','sdm',16,14.0,13.9),('AliMeeting test','alimeeting',20,12.5,10.8),
               ('AISHELL-4 test','aishell4',20,9.8,10.1),('NOTSOFAR-1 SC','nsf',160,17.9,16.7),
               ('MSDWild few.val','msdwild',490,15.6,15.8),('DIHARD3 full','dihard3',259,14.5,14.5),
               ('RAMC test','ramc',43,11.,11.),('VoxConverse v0.3 test','voxconverse',232,9.2,9.1)]
def diarizen_dither_summary(draws,model,target):
    """Every draw of the README conversion of the unstable AISHELL-4 meeting (evidence/inputs/diarizen-aishell4-dither-repetition.json)."""
    rows=[r for r in draws['models'][model]['draws'] if isinstance(r['draw'],int)]   # 'repeat-of-00' repeats draw 0 (determinism check)
    inside=sum(abs(r['corpus_DER_percent']-target)<=.1 for r in rows)
    return (f"README conversion repeated {len(rows)} times on L_R004S02C01 (other 19 meetings from the first run): corpus DER "
            +', '.join(f"{r['corpus_DER_percent']:.2f} ({r['speakers']} speakers)" for r in rows)
            +f'; {inside} of {len(rows)} inside {target} +- 0.10. No draw is selected.')


def diarizen_score(name,corpus,n):
    f=diarizen_score_file(OUT/name,corpus,BASE)
    if f is None:return None
    m=re.search(r'^\*+ OVERALL \*+\s+([\d.]+)',f.read_text(),re.M)
    if not m:return None
    data=json.loads((f.parent/'recordings.json').read_text())
    assert len(data)==len({r['uri'] for r in data})==n
    for r in data:assert file_hash(f.parent/(r['uri']+'.rttm'))==r['output_sha256']
    if corpus=='sdm':
        confirm_ami(f.parent,'sdm','diarizen')
    elif corpus=='aishell4':
        pre=[json.loads(line) for line in (f.parent/'preprocessing.jsonl').read_text().splitlines()]
        hashes={r['uri']:r['lossless_sha256'] for r in pre}
        archive=json.loads((BASE/'locks/aishell4.json').read_text())
        raw={Path(r['rfilename']).stem:r['lfs']['sha256'] for r in archive['files'] if r['rfilename'].endswith('.flac')}
        assert len(pre)==n and raw=={r['uri']:r['source_sha256'] for r in pre}
        assert hashes=={r['uri']:r['input_sha256'] for r in data}
    elif corpus=='alimeeting':
        archive=json.loads((ROOT/'data/alimeeting/manifest.json').read_text())
        raw={Path(r['file']).stem:file_hash(ROOT/'data/alimeeting'/r['file'])
             for r in archive['files'] if r['channels']==8}
        assert raw=={r['uri']:r['input_sha256'] for r in data}
    else:
        path=ROOT/'data/diarization-benchmarks'/corpus
        key='sha256'
        if corpus=='voxconverse':
            path=ROOT/'data/voxconverse'
            key='lossless_sha256'
            manifest=json.loads((path/'manifest.json').read_text())
            turns=[]
            for record in manifest:
                ref=path/'refs'/(record['uid']+'.rttm')
                assert file_hash(ref)==record['reference_sha256']
                turns.extend(line for line in ref.read_bytes().splitlines() if line.strip())
            assert (f.parent/'reference.txt').read_bytes()==b'\n'.join(turns)+b'\n'
        raw={r['uid']:r[key] for r in json.loads((path/'manifest.json').read_text())}
        assert raw=={r['uri']:r['input_sha256'] for r in data}
    return float(m[1])
for dataset,corpus,n,v1,v2 in selected('diarizen',diarizen_sets):
    for model,target,overlap in [('diarizen',v1,'2'),('diarizen-v2',v2,'4')]:
        name=model+'-'+('aishell4-sox' if corpus=='aishell4' else corpus)
        second=model+'-independent-'+corpus
        if (model,corpus)==('diarizen','sdm'):
            name='diarizen-gpu-batch4-sdm'
            second='diarizen-independent-sdm-3'
        value=diarizen_score(name,corpus,n)
        rep=diarizen_score(second,corpus,n)
        status='BLOCKED' if corpus=='dihard3' else 'NOT_EVALUATED'
        if value is not None:
            status='SCORE_MISMATCH' if abs(value-target)>.1 else 'AWAITING_INDEPENDENT_RUN'
            if rep is not None:
                argv=json.loads((OUT/second/'command.json').read_text())
                assert Path(argv[0])==ROOT/'env/diarizen-independent/bin/python' and argv[2:4]==[model,corpus]
                assert Path(argv[4]).resolve()==(OUT/second).resolve()
                logs=list((ROOT/'logs').glob(second+'*.log'))
                if corpus=='voxconverse':
                    logs.append(ROOT/'logs/diarizen-vox-side.log')
                assert any(p.is_file() and (str(ROOT/'env/diarizen-independent')+'/lib/') in p.read_text(errors='replace') for p in logs)
                if status=='AWAITING_INDEPENDENT_RUN':
                    status='FULLY_REPRODUCED' if abs(rep-target)<=.1 else 'INDEPENDENT_MISMATCH'
        note = 'Full licensed evaluation audio unavailable.' if status=='BLOCKED' else ''
        if corpus=='voxconverse' and value is not None:
            note = voxconverse_input_note()
            if note and status=='FULLY_REPRODUCED':
                status='PROTOCOL_UNVERIFIED'
        if corpus=='aishell4' and value is not None:
            # PROTOCOL.md "DiariZen AISHELL-4 repeatable SoX dither": one registered fixed-seed conversion.
            note=(f"The authors' SoX mono conversion seeds its dither from the clock. The first conversion gave {value:.5f}%"
                  +(f' and the independent conversion {rep:.5f}%' if rep is not None else '')+'. ')
            fixed_a,fixed_b=model+'-aishell4-soxr',model+'-independent-aishell4-soxr'
            first_fixed=diarizen_score(fixed_a,corpus,n)
            second_fixed=diarizen_score(fixed_b,corpus,n)
            if first_fixed is not None:
                mono=lambda run:{r['uri']:r['mono_wav_sha256'] for r in map(json.loads,(OUT/run/'preprocessing.jsonl').read_text().splitlines())}
                argv=json.loads((OUT/fixed_a/'command.json').read_text())
                assert Path(argv[0])==ROOT/'env/diarizen-gpu/bin/python' and argv[2:4]==[model,corpus] and '--sox-repeatable' in argv
                note+=f'Registered fixed-seed conversion (sox -R): {first_fixed:.5f}% in the first installation'
                if second_fixed is None:
                    note+=(', outside the tolerance, so the independent run was not started.' if abs(first_fixed-target)>.1
                           else '; independent run pending.')
                else:
                    argv=json.loads((OUT/fixed_b/'command.json').read_text())
                    assert Path(argv[0])==ROOT/'env/diarizen-independent/bin/python' and argv[2:4]==[model,corpus] and '--sox-repeatable' in argv
                    assert mono(fixed_a)==mono(fixed_b) and len(mono(fixed_a))==n
                    note+=f' and {second_fixed:.5f}% in the independent installation, each converting to byte-identical mono PCM.'
                    note+=(' Not scored (audit remediation 2026-11-28, audit/machinery/FINDINGS.md M3): the fixed seed is not the '
                           "authors' command and was registered after both checkpoints' clock-seeded independent runs had failed; the "
                           'scored pair is the clock-seeded conversion of the README command.')
                repetition=BASE/'evidence/inputs/diarizen-aishell4-dither-repetition.json'
                if repetition.is_file():
                    draws=json.loads(repetition.read_bytes())
                    note+=' '+diarizen_dither_summary(draws,model,target)
        scores=ramc_two_participant() if corpus=='ramc' else {}
        if corpus=='ramc':
            # Audit remediation 2026-11-28: the publisher RTTM is scored; the two-participant re-score is only reported.
            note=ramc_unverified_note([scores[name],scores[second]]) if name in scores and second in scores else ramc_reference_note
            if value is not None:
                status='PROTOCOL_UNVERIFIED'
                for environment,run,measured in [('A',name,value),('B',second,rep)]:
                    control=BASE/'evidence/inputs'/(run+'-label-control-full.json')
                    if measured is None or not control.is_file():
                        continue
                    reference_check=json.loads(control.read_text())
                    assert reference_check['run']==run and reference_check['recordings']==n and not reference_check['pilot']
                    assert math.isclose(reference_check['scores']['publisher']['DER_percent'],measured,abs_tol=1e-9)
                    participant_der=reference_check['scores']['participants']['DER_percent']
                    note+=f" Environment {environment} two-participant reference control: {participant_der:.8f}% DER."

        add('diarizen',dataset,'WavLM Large 80%, 16 s, '+overlap+'-speaker overlap', 'DER_percent',target,value,status,
            name if value is not None else '',second if rep is not None else '',independent_value=rep,checkpoint=HUB[model]['revision'],
            notes=note)
spatex_rosters = json.loads((BASE/'evidence/inputs/spatex-scene-channels.json').read_text())['subsets']
spatex_notes = {}

@lru_cache(maxsize=None)
def spatex_repeat(subset):
    folder=OUT/'spatex-cpu-repeat'/subset
    if not (folder/'completed.json').is_file():
        return {}
    record=json.loads((folder/'completed.json').read_text())
    proof=folder/'command.json'
    assert file_hash(proof)==record['command_sha256']
    config=json.loads(proof.read_text())
    assert config['command'][0]==str(ROOT/'env/spatex/bin/python') and '--use_cuda' not in config['command']
    assert config['source_commit']==SOURCES['spatex']['commit'] and config['checkpoint_sha256']==file_hash(ROOT/'src/spatex/checkpoints/spatex_variable.pt')
    data=OUT/'spatex-regenerated/data/seg_2s'/subset
    assert len(list((data/'mixture').glob('*.wav')))==record['scenes']==500
    assert all(file_hash(data/p)==digest for p,digest in config['inputs'].items())
    table=folder/'metrics'/(subset+'.txt')
    assert file_hash(table)==record['metrics_sha256']
    detail=folder/'per_scene/seg_2s'/subset/'spatex_variable/per_sample.csv'
    assert file_hash(detail)==record['per_scene_sha256']
    primary=OUT/'spatex-gpu-regenerated'/detail.relative_to(folder)
    with primary.open() as first, detail.open() as second:
        keys1=[r['sample_key'] for r in csv.DictReader(first)]
        keys2=[r['sample_key'] for r in csv.DictReader(second)]
    assert len(set(keys2))==len(keys2)==500 and keys1==keys2
    return record['metrics']


@lru_cache(maxsize=1)
def matched_spatial_repeat():
    from spatex_figure2 import matched_comparison
    folder = OUT/'spatex-matched-doa-independent'
    evidence = BASE/'evidence/inputs/spatex-matched-doa-independent.json'
    if not evidence.is_file():
        return {}
    proof = matched_comparison(folder,500)
    assert proof==json.loads(evidence.read_bytes())
    return proof['independent']


@lru_cache(maxsize=1)
def recovered_spatex_units():
    from spatex_figure2 import measured_magnitudes
    report=json.loads((BASE/'evidence/inputs/spatex-recovered-table-comparison.json').read_bytes())
    units={}
    for condition,subset in [('4ch fixed','1_4ch_fixed'),('2–8 matched','3_var_match')]:
        data=report['subsets'][subset]
        pair=[]
        # The table release defaults to eight inputs. The direction evaluator defaults to two.
        # Combine their metrics only on the same reconstructed input manifest in both environments.
        branch='default-batch-' if all('default-batch-'+d+'_500' in data for d in ('cpu','cuda')) else ''
        for device in ('cuda','cpu'):
            values=data.get(branch+device+'_500',{})
            direction=data.get(device+'_500',{})
            if not values or 'zero_degree' not in direction:
                break
            table=OUT/'spatex-recovered-seed'/('table-'+branch+device)/subset/'500'
            spatial=table.parents[2]/('spatial-'+device)/subset/'500'
            assert file_hash(table/'completed.json')==values['receipt_sha256']
            assert file_hash(table/'metrics'/(subset+'.txt'))==values['native_metrics_sha256']
            assert file_hash(spatial/'comparison.json')==direction['spatial_receipt_sha256']
            assert json.loads((table/'command.json').read_bytes())['input_hash_manifest']==json.loads(
                (spatial/'comparison.json').read_bytes())['input_manifest_sha256']
            pair.append(({**values['native_metrics'],**direction['zero_degree']},str(table.relative_to(OUT)),
                         str(spatial.relative_to(OUT))))
        if len(pair)==2:
            units[condition]=pair
    curves={device:measured_magnitudes(device,recovered=True) for device in ('cpu','cuda')}
    for magnitude in (curves['cpu'].keys() & curves['cuda'].keys()) - {0}:
        pair=[]
        for device in ('cuda','cpu'):
            table=curves[device][magnitude]
            name=f'spatex-recovered-doa-{device}-1_4ch_fixed'
            pair.append((dict(reference_scale_invariant_signal_noise_ratio_i=table['SI_SNRi_dB'],
                              DOA_drift_deg=table['DOA_drift_deg']),name))
        units[f'4ch fixed, absolute DOA cue error {magnitude} deg']=pair
    return units


def spatex_row(model,dataset,condition,metric,target,actual,status,evidence,independent='',**kwargs):
    corrected=recovered_spatex_units().get(condition)
    if corrected:
        first,second=corrected
        previous=kwargs.get('independent_value')
        kwargs['notes']=(f"Earlier generated population: {actual} / {previous} ({evidence}, {independent}). "
                         "The historical validation seed matches the microphone roster. Original two-second WAVs remain unverified.")
        path_index=2 if len(first)==3 and metric in ('Figure2_reference_SI_SNRi_dB','DOA_drift_deg','Pres_at_5_percent') else 1
        actual,evidence=first[0][metric],first[path_index]
        kwargs['independent_value'],independent=second[0][metric],second[path_index]
        status='PROTOCOL_UNVERIFIED'
    add(model,dataset,condition,metric,target,actual,status,evidence,independent,**kwargs)


for condition, subset in selected('spatex',[('4ch fixed','1_4ch_fixed'),('2–8 matched','3_var_match'),('2–8 unmatched','4_var_unmatch')]):
    evidence = spatex_rosters[subset]
    assert evidence['scenes'] == 500
    different = evidence['different_microphone_count']
    spatex_notes[condition] = (f'{different}/500 WAVs in the initial reconstruction differ in microphone count from the archived author roster.'
                               if different else 'All 500 have four microphones. Paper evaluation WAV hashes unavailable.')
    recovered=BASE/'evidence/inputs/spatex-recovered-table-comparison.json'
    if recovered.is_file():
        check=json.loads(recovered.read_bytes())['subsets'][subset].get('microphones')
        if check:
            spatex_notes[condition]+=f" Reconstructing the older scene seed gives {len(check['differences'])}/500 microphone-count differences. Separate raw runs are tracked in spatex-recovered-seed."
    if condition=='2–8 unmatched':
        counts=json.loads((BASE/'evidence/inputs/spatex-unmatched-geometry-roster-500.json').read_bytes())
        assert counts['examined']==500 and counts['original_differences']==different
        spatex_notes[condition]+=f" The corrected generator gives {counts['corrected_differences']}/500 channel-count differences before room simulation. Identity of the paper waveforms is unverified."
for dataset,metric,target,filename in selected('spatex',[('4ch fixed','reference_scale_invariant_signal_noise_ratio_i',12.9,'1_4ch_fixed'),
        ('2–8 matched','reference_scale_invariant_signal_noise_ratio_i',14.23,'3_var_match'),
        ('2–8 unmatched','reference_scale_invariant_signal_noise_ratio_i',13.82,'4_var_unmatch')]):
    path=OUT/'spatex-gpu-regenerated/metrics'/(filename+'.txt')
    value=None
    if path.exists():
        lines=[x.split() for x in path.read_text().splitlines() if x and not x.startswith('#')]
        value=float(dict(zip(lines[0],lines[1]))[metric])
    second=spatex_repeat(filename).get(metric)
    spatex_row('spatex','LibriSpeech test-clean, 500 generated mixtures',dataset,metric,target,value,
        'BLOCKED','spatex-gpu-regenerated' if value is not None else '',
        f'spatex-cpu-repeat/{filename}' if second is not None else '',notes=spatex_notes[dataset],independent_value=second)
for condition,targets in selected('spatex',[
    ('2–8 matched',dict(reference_signal_noise_ratio_i=14.81,pesq_nb=3.41,stoi=.891,delta_IPD_mean=.615,
                        delta_ITD_gccphat_mean=6.,delta_ILD_mean=.165,DOA_drift_deg=2.871,Pres_at_5_percent=90.4)),
    ('4ch fixed',dict(delta_IPD_mean=.614,delta_ITD_gccphat_mean=5.)),
    ('9–10 matched',dict(reference_scale_invariant_signal_noise_ratio_i=15.04)),
    ('9–10 unmatched',dict(reference_scale_invariant_signal_noise_ratio_i=15.98,reference_signal_noise_ratio_i=16.26,
                          pesq_nb=3.65,stoi=.923,delta_IPD_mean=.604,delta_ITD_gccphat_mean=6.89,delta_ILD_mean=.203,
                          DOA_drift_deg=1.235,Pres_at_5_percent=97.0))]):
    values={}
    if condition in ('2–8 matched','4ch fixed'):
        stem='3_var_match' if condition=='2–8 matched' else '1_4ch_fixed'
        file=OUT/'spatex-gpu-regenerated/metrics'/(stem+'.txt')
        if file.exists():
            lines=[l.split() for l in file.read_text().splitlines() if l and not l.startswith('#')]
            values=dict(zip(lines[0][1:],map(float,lines[1][1:])))
    spatial_dir=OUT/'spatex-doa/spatex_variable/3_var_match'
    if condition=='2–8 matched' and (spatial_dir/'summary.csv').is_file():
        with (spatial_dir/'per_sample.csv').open() as stream:
            scenes=list(csv.DictReader(stream))
        with (spatial_dir/'summary.csv').open() as stream:
            spatial=list(csv.DictReader(stream))
        assert len(scenes)==len({r['sample_key'] for r in scenes})==500
        assert len(spatial)==1 and float(spatial[0]['doa_offset_deg'])==0 and int(spatial[0]['n_samples'])==500
        values.update(DOA_drift_deg=float(spatial[0]['mean_doa_drift_deg']),
                      Pres_at_5_percent=100*float(spatial[0]['pres_at_5deg']))
    for metric,target in targets.items():
        spatial_metric = metric in ('DOA_drift_deg','Pres_at_5_percent')
        source='spatex-doa' if spatial_metric else 'spatex-gpu-regenerated'
        second=spatex_repeat(stem).get(metric) if condition in ('2–8 matched','4ch fixed') else None
        second_source = ''
        if spatial_metric and condition=='2–8 matched':
            second = matched_spatial_repeat().get(metric)
            second_source = 'spatex-matched-doa-independent' if second is not None else ''
        elif second is not None:
            second_source = f'spatex-cpu-repeat/{stem}'
        dataset = ('LibriSpeech test-clean, 1,000 mixtures (500 each with 9 and 10 microphones)'
                   if condition.startswith('9–10') else 'LibriSpeech test-clean, 500 generated mixtures')
        spatex_row('spatex',dataset,condition,metric,target,values.get(metric),
            'BLOCKED',source if metric in values else '',second_source,
            independent_value=second,
            notes=spatex_notes.get(condition,'The published builder does not generate the original 9–10-channel evaluation sets.'))
spatex_release = json.loads((BASE/'evidence/inputs/spatex-checkpoint-coverage.json').read_text())
assert spatex_release['released_checkpoint']['epoch'] == 85 and spatex_release['fixed4_unreleased_checkpoint']=='97.pt'
for metric,target in selected('spatex',spatex_release['fixed4_targets'].items()):
    spatex_row('spatex','LibriSpeech test-clean, 500 generated mixtures','4ch fixed, fixed-array training',metric,target,None,
        'BLOCKED','evidence/inputs/spatex-checkpoint-coverage.json',checkpoint='SPATEX fixed-4 (97.pt unavailable)',
        notes='Table 3 uses the separately trained fixed-4 model. The author released its per-scene metrics and training configuration, but only the variable-array epoch-85 weights.')
if not args.model or 'spatex' in args.model:
    from spatex_figure2 import measured_magnitudes
    targets=json.loads((BASE/'evidence/inputs/spatex-figure2-targets.json').read_bytes())['magnitudes']
    first_curve, repeat_curve = measured_magnitudes('cuda'), measured_magnitudes('cpu')
    for training, curve in targets.items():
        variable = training == 'variable-array'
        variant = None if variable else 'SPATEX fixed-4 (97.pt unavailable)'
        for degrees, paper in curve.items():
            magnitude = int(degrees)
            condition = '4ch fixed' if variable else '4ch fixed, fixed-array training'
            if magnitude:
                condition += f', absolute DOA cue error {magnitude} deg'
            for key, target in paper.items():
                metric = 'reference_scale_invariant_signal_noise_ratio_i' if key == 'SI_SNRi_dB' else 'DOA_drift_deg'
                if not magnitude and key == 'SI_SNRi_dB':
                    # Figure 2 provides separate unrounded signed results at the Table 3 operating point.
                    metric = 'Figure2_reference_SI_SNRi_dB'
                first = first_curve.get(magnitude,{}).get(key) if variable else None
                second = repeat_curve.get(magnitude,{}).get(key) if variable else None
                note = 'Figure 2 uses the mean of the signed offsets at each magnitude. Original fixed-array scene waveforms unavailable.'
                if not variable:
                    note += ' The separately trained epoch-97 weights are unavailable.'
                spatex_row('spatex','LibriSpeech test-clean, 500 generated mixtures',condition,metric,target,first,'BLOCKED',
                    'spatex-figure2-cuda' if first is not None else 'evidence/inputs/spatex-figure2-targets.json',
                    'spatex-figure2-cpu' if second is not None else '',independent_value=second,checkpoint=variant,notes=note)
for dataset,cond,metrics,why,path in selected('phasecoder',[
    ('RSL2019 dev','6M, development recordings',{'MAE_deg':4.33,'Acc10_percent':95.54},
     'Both environments inferred all 25,919 usable recordings among 25,920 published speech WAVs. One member is stereo. Paper development roster and speech-active frames unverified.','phase-rsl-dev-fractional'),
    ('RSL2019 test','6M, 80 recordings',{'MAE_deg':11.63,'Acc10_percent':82.31},'All 80 raw recordings inferred in the recording authors’ axes. Four WebRTC diagnostics are available. Exact scorer and speech-active frames unverified.','phase-rsl-fractional'),
    ('LOCATA dev+eval','6M, NAO first 8, tasks 1+2',{'MAE_deg':7.44,'Acc10_percent':86.96},'Official per-recording microphone coordinates used in both raw runs. Released corpus has 16+15 recordings, paper uses 16+14. Population and multi-source frame rule unconfirmed.','phase-locata-tracked'),
    ('LOCATA dev+eval','6M, NAO first 8, task 3',{'MAE_deg':9.85},'8 raw recordings, 743 windows. With tracked input geometry and centroid, 466 valid centers have pooled MAE 12.25812 deg in both environments. Published speech mask and silence rule unverified.','phase-task3-tracked')]):
    for metric,target in metrics.items():add('phasecoder',dataset,cond,metric,target,None,'BLOCKED',path,notes=why)
for dataset,mae,accuracy in selected('phasecoder',[('RSL2019 dev',22.12,28.03),('RSL2019 test',27.77,45.73),('LOCATA dev+eval',12.87,40.00)]):
    for metric,target in [('MAE_deg',mae),('Acc10_percent',accuracy)]:
        add('phasecoder',dataset,'1.5M small, Table 1',metric,target,None,'BLOCKED','evidence/inputs/phase-checkpoint-availability.json',
            checkpoint='PhaseCoder-1.5M (unavailable)',notes='The official repository releases only the 6,138,437-parameter checkpoint. The small checkpoint is required.')
# Each row of values comes directly from the indicated table in arXiv:2505.05657v3.
# Five trials are shared by the mean, the per-metric oracle maximum, and the mixture-SNR selection.
array_conditions = [
    (1, 'SMS-WSJ test_eval92', '1/3/5', [15.8,15.0,3.38,.865], [1.2,1.3,.12,.020], [17.2,16.5,3.52,.888], [16.9,16.2,3.49,.884]),
    (2, 'Spatialized WSJ0-2Mix test', '1/2/3/4', [16.1,15.3,3.47,.877], [.6,.6,.07,.012], [16.8,16.0,3.54,.891], [16.6,15.8,3.52,.886]),
    (4, 'Spatialized WSJ0-2Mix test', '1/2', [14.5,13.7,3.32,.853], [.7,.7,.08,.014], [15.3,14.6,3.41,.870], [15.1,14.3,3.39,.865]),
    (5, 'Spatialized WSJ0-2Mix test', '1/2/3', [15.7,15.0,3.44,.872], [.6,.7,.07,.012], [16.4,15.7,3.52,.886], [16.3,15.5,3.49,.881]),
    (6, 'SMS-WSJ test_eval92', '1/2/3/4/5/6', [16.3,15.4,3.45,.873], [1.2,1.3,.12,.019], [17.6,16.9,3.59,.896], [17.4,16.6,3.56,.891]),
    (7, 'Spatialized WSJ0-3Mix test', '1/2/3/4', [12.8,11.8,3.11,.791], [1.2,1.3,.16,.028], [14.3,13.4,3.31,.816], [14.0,13.0,3.27,.807]),
]
def arraydps_full_summary(table, speakers, channels, independent=False):
    suffix = '-independent' if independent else ''
    scores = OUT/f'arraydps-table{table}{suffix}-scores'
    trials = OUT/f'arraydps-table{table}-{"independent" if independent else "primary"}'
    summary_path = scores/'summary.json'
    if not summary_path.is_file():
        return None
    result=json.loads(summary_path.read_text())
    assert result['full'] and result['files']==3000 and result['mode']=='five trials' and result['speakers']==speakers
    protocol=json.loads((trials/'protocol.json').read_text())
    assert protocol['independent']==independent and protocol['table']==table and protocol['channels']==channels
    assert protocol['checkpoint_sha256']==file_hash(ROOT/'models/arraydps/model_ckpt.pt')
    ds=ROOT/f'data/arraydps/merl-{speakers}mix-test'
    roster=json.loads((ds/'manifest.json').read_text())
    assert len(roster)==len({r['id'] for r in roster})==3000
    for i, source in enumerate(roster):
        assert source['index']==i
        row=json.loads((scores/f'{i:04d}.json').read_text())
        assert row['index']==i and row['id']==source['id'] and len(row['trials'])==5
        assert row['input_manifest_sha256']==file_hash(ds/f'{i:04d}/manifest.json')
        for j, trial in enumerate(row['trials']):
            path=trials/f'{i:04d}'/f'trial{j}'/'recordings.json'
            assert file_hash(path)==trial['trial_receipt_sha256']
            generation=json.loads(path.read_text())
            assert generation['mixture_sha256']==source['files']['mix']['sha256'] and generation['steps']==400
            assert generation['guidance']=='paper C.2 equations 57 and 58' and generation['channels']==list(range(1,channels+1))
            assert generation['executable']==protocol['executable']
    return result


for table, dataset, channels, means, stds, maxima, ml in selected('arraydps',array_conditions):
    metrics = ('SDR_dB', 'SI_SDR_dB', 'PESQ', 'eSTOI')
    result = repeat = None
    if dataset.startswith('SMS-WSJ'):
        status, path = 'BLOCKED', 'arraydps-prior.pt'
        note = 'Missing 333 WSJ0 si_et_20 originals or the complete 1,332 observations and reverberant reference images.'
    else:
        speakers=3 if table==7 else 2
        result=arraydps_full_summary(table,speakers,len(channels.split('/')))
        repeat=arraydps_full_summary(table,speakers,len(channels.split('/')),independent=True)
        status, path = 'NOT_EVALUATED', 'arraydps-equations-cpu-smoke'
        note = 'MERL test roster and public waveform controls available. Awaiting complete five-trial raw inference and scorer verification.'
        if result is not None:
            status, path = 'PROTOCOL_UNVERIFIED', f'arraydps-table{table}-scores'
            note = 'All 3000 raw test observations scored. Authors did not release their four-metric scorer or its permutation and standard-deviation conventions.'
    for policy, key, targets in [('A mean of five','mean',means), ('A-Max oracle best per metric','oracle_max',maxima), ('A-ML highest mixture reconstruction SNR','maximum_likelihood',ml)]:
        condition = f'Table {table}, ArrayDPS-{policy}, mics {channels}'
        comparisons=[(metric,key,metric,target) for metric,target in zip(metrics, targets)]
        if key=='mean':
            comparisons.extend((metric,'mean_within_mixture_std',metric+'_within_mix_std',target) for metric,target in zip(metrics,stds))
        for metric,statistic,label,target in comparisons:
            add('arraydps',dataset,condition,label,target,result[metric][statistic] if result else None,status,path,
                f'arraydps-table{table}-independent-scores' if repeat else '',notes=note,
                independent_value=repeat[metric][statistic] if repeat else None)


def dixtral_summary_score(name,expected_environments):
    folder=OUT/name
    if not (folder/'rouge.json').is_file():return None
    summary=json.loads((folder/'rouge.json').read_text())
    shards=json.loads((folder/'shards.json').read_text())
    assert summary['recordings']==shards['recordings']==160 and summary['prompts']==shards['prompts']==758
    assert summary['metric']=='ROUGE-L F1, max of 5, no stemming'
    assert file_hash(ROOT/'data/manifests/notsofar1/notsofar1_sdm_eval_set_240629.1_eval_small_with_GT_cutset_qa.jsonl.gz')==shards['cutset_sha256']
    seen=set()
    for entry in shards['files']:
        shard=Path(entry['folder'])
        proof=shard/'command.json'
        cmd=json.loads(proof.read_text()) if proof.exists() else json.loads((shard/'cpu-prefix.json').read_text())['command']
        assert cmd[0] in {str(ROOT/'env'/e/'bin/python') for e in expected_environments}
        assert file_hash(shard/'predictions.jsonl')==entry['sha256']
        items=[json.loads(line) for line in (shard/'predictions.jsonl').read_text().splitlines()]
        ids={(r['cut'],r['speaker']) for r in items}
        assert len(ids)==len(items)==entry['count'] and seen.isdisjoint(ids)
        seen.update(ids)
    assert len(seen)==758 and seen=={(r['cut'],r['speaker']) for r in summary['items']}
    assert all(len(r['scores'])==5 and max(r['scores'])==r['best'] for r in summary['items'])
    assert abs(summary['rougeL_percent']-100*sum(r['best'] for r in summary['items'])/758)<1e-9
    return summary['rougeL_percent']

for metric,target in selected('dixtral',[('content_accuracy',73.0),('emotion_accuracy',47.6),('gender_accuracy',95.5),('ROUGE-L',41.4)]):
    val=rep=None
    first_name,repeat_name='dixtral-summary-complete','dixtral-independent-complete'
    if metric=='ROUGE-L':
        from dixtral_qa_native import full_summary, qa_paths
        pinned=(qa_paths(False,True)[0]/'native-summary.json').is_file()
        native,second=full_summary(False,pinned),full_summary(True,pinned)
        if native is None:
            val=dixtral_summary_score(first_name,['dixtral','dixtral-gpu'])
            rep=dixtral_summary_score(repeat_name,['dixtral-independent'])
            decoding_note='One question per generation. Full native four-question batch score pending.'
        else:
            first_name,val,unequal=native
            decoding_note=f'Official four-question batches, first native answer per prompt. {unequal}/758 prompts returned different text across their references.'
            decoding_note+=' Both labels and answers are recorded with the evaluation runtime. '+('PyTorch 2.10.0 CUDA.' if pinned else 'PyTorch 2.8.0 CUDA, release requirements specify 2.10.0.')
            if second is not None:
                repeat_name,rep,independent_unequal=second
                decoding_note+=f' Independent run: {independent_unequal}/758 prompts differed.'
        status='NOT_EVALUATED' if val is None else 'SCORE_MISMATCH' if abs(val-target)>.1 else 'AWAITING_INDEPENDENT_RUN'
        if status=='AWAITING_INDEPENDENT_RUN' and rep is not None:
            status='PROTOCOL_UNVERIFIED' if abs(rep-target)<=.1 else 'INDEPENDENT_MISMATCH'
        if native is None and val is not None:
            status='PROTOCOL_UNVERIFIED'
        note=decoding_note+' Table 4 specifies the maximum of five ROUGE-L references. Original tokenizer, stemming and aggregation implementation are unconfirmed.'
    else:
        status='BLOCKED'
        note='The public Table 4 groups give 8,924 content, 2,304 emotion and 884 gender device-question inputs. Three original-audio questions passed inference and input verification. Table 1 differs from the released roster. Original Gemini judge prompt unavailable.'
    evidence = first_name if val is not None else ''
    if status=='BLOCKED':
        evidence = 'evidence/inputs/dixtral-eval-roster.json'
    add('dixtral','NSF-QA eval','far-field, QA fine-tuned, '+('speaker summary' if metric=='ROUGE-L' else metric.removesuffix('_accuracy')+' QA'),
        metric,target,val,status,evidence,
        repeat_name if rep is not None else '',notes=note,independent_value=rep)
from dixtral_asr_runs import datasets as dixtral_asr_datasets, read_full as dixtral_asr_full, run_paths as dixtral_paths, torch_versions as dixtral_torch_versions
if selected('dixtral', True):
    table3=json.loads((BASE/'evidence/inputs/dixtral-asr-protocol.json').read_bytes())['table_3']
    for key,dataset in dixtral_asr_datasets.items():
        spec=table3[dataset]
        target=spec['cpWER_percent']
        pinned=(dixtral_paths(key,pinned=True)[0]/'score.json').is_file()
        first=dixtral_asr_full(key,pinned=pinned)
        second=dixtral_asr_full(key,True,pinned)
        value=first['cpWER_percent'] if first else None
        repeat=second['cpWER_percent'] if second else None
        if value is None:
            state='BLOCKED' if 'cutset_sha256' not in spec else 'NOT_EVALUATED'
        elif abs(value-target)>.1:
            state='SCORE_MISMATCH'
        elif repeat is None:
            state='AWAITING_INDEPENDENT_RUN'
        else:
            state='FULLY_REPRODUCED' if abs(repeat-target)<=.1 else 'INDEPENDENT_MISMATCH'
        note='Original Table 3, QA+Summ ft checkpoint, ASR decode profile, native concatenated minimum-permutation WER.'
        if pinned:
            note+=' Uses the CUDA builds pinned by the authors. Earlier 2.8.0 runs are retained in separate output directories.'
        if first or second:
            requirements=(ROOT/'src/dixtral/requirements.txt').read_text().splitlines()
            expected,=[line.removeprefix('torch==') for line in requirements if line.startswith('torch==')]
            versions=set()
            for run,independent in ((first,False),(second,True)):
                if run:
                    versions.update(dixtral_torch_versions(key,run,independent,pinned))
            if any(version.split('+')[0]!=expected for version in versions):
                state='PROTOCOL_UNVERIFIED'
                note+=f" Completed GPU groups used PyTorch {', '.join(sorted(versions))}. The pinned repository requires {expected}. Full-split equivalence has not been established."
        if key=='mixer6':
            note+=' Licensed CH4 evaluation audio and corresponding author manifest are unavailable.'
        add('dixtral',dataset,'Table 3, oracle diarization, target-speaker ASR','cpWER_percent',target,value,state,
            dixtral_paths(key,pinned=pinned)[0].name if first else 'evidence/inputs/dixtral-asr-protocol.json',
            dixtral_paths(key,True,pinned)[0].name if second else '',notes=note,independent_value=repeat)
from moss_runs import read_run, targets as moss_targets
for corpus,dataset,name,mean,condition,note in selected('moss',[
    ('AISHELL-4','aishell','moss-aishell-original',False,'Table 2, original 8-channel mean','The official reader ingests the eight-channel source FLAC directly. All 10,572 annotated turns and per-speaker partitions match official TextGrids.'),
    ('Podcast','google','moss-google',False,'Table 2, timestamped prompt','All 25 recordings match Table 1 annotated end-time and speaker statistics.'),
    ('Movies','movies','moss-movies-paper',False,'Table 2, Movies prompt','Mean duration differs from Table 1. 16 of 800 distributed transcripts are empty.'),
    ('Movies','movies','moss-movies-paper',False,'Table 2, Movies prompt, untimed annotation','All 800 audio hashes match the timed release. The two releases differ on normalized text in 3 clips and speaker-attributed content in 5.'),
    ('AliMeeting','alimeeting','moss-ali-mean',False,'Table 2, far-array mean','Paper does not specify AliMeeting input channel or prompt.')]):
    folder=OUT/name
    second=OUT/(name+'-independent' if dataset=='aishell' else 'moss-'+dataset+'-independent')
    run=read_run(folder,dataset,'moss',mean,untimed='untimed annotation' in condition)
    repeat=read_run(second,dataset,'moss-independent',mean,untimed='untimed annotation' in condition)
    # The collaborator's implementation is available. The exact Table 2 scorer is unidentified.
    status='PROTOCOL_UNVERIFIED' if run or repeat else 'NOT_EVALUATED'
    note+=' Appendix A.2 transforms applied before collaborator scoring. The original Table 2 scoring executable is unconfirmed.'
    if dataset=='google' and run is not None and (BASE/'evidence/inputs/moss-podcast-extent.json').is_file():
        coverage=json.loads((BASE/'evidence/inputs/moss-podcast-extent.json').read_text())
        assert coverage['metrics']==run['values'] and coverage['recordings']==25
        note+=f" Last complete predicted segment ended over 60 s before the last reference in {coverage['totals']['end_before_reference_by_over_60s']}/25. Edlib verified all CER and cpCER error counts."
    for i,(metric,t) in enumerate(zip(('CER_percent','cpCER_percent','delta_cp_pp'),moss_targets[dataset],strict=True)):
        add('moss',corpus,condition,metric,t,run['values'][i] if run else None,status,name if run else '',
            second.name if repeat else '',notes=note,independent_value=repeat['values'][i] if repeat else None)
from dicow_runs import aligned_path, batch_layout, conditions, direct_run, native_path, predicted_path, primary_path, reference_path, verify_run
for corpus,suffix,n,ref,diar,stem in selected('dicow',conditions):
    for condition,t in [('oracle',ref),('DiariZen',diar)]:
        mask=condition=='DiariZen'
        folder=primary_path(suffix,mask)
        second=OUT/('dicow-independent-'+suffix+'-'+('diar' if mask else 'oracle'))
        if folder.name.endswith('-native') or (native_path(second)/'score.json').is_file():
            second=native_path(second)
            folder=native_path(OUT/('dicow-'+suffix+'-'+('diar' if mask else 'oracle')+'-ctc'))
        direct=mask and any((direct_run(suffix,rep)/'score.json').is_file() for rep in (False,True))
        if direct:
            folder,second=direct_run(suffix),direct_run(suffix,True)
        val=verify_run(folder,reference_path(stem),n,'dicow-paper',mask)
        rep=verify_run(second,reference_path(stem),n,'dicow-independent',mask)
        if val is None:
            status='AWAITING_PRIMARY_RUN' if rep is not None else 'NOT_EVALUATED'
        else:
            status='SCORE_MISMATCH' if abs(val-t)>.1 else 'AWAITING_INDEPENDENT_RUN'
        if val is not None or rep is not None:
            manifest_sha=file_hash(reference_path(stem))
            if suffix.startswith(('lsmix-','libri')):
                comparison=json.loads((BASE/'evidence/inputs/dicow-mixture-emma-references.json').read_bytes())[suffix]
                assert comparison['cutset_sha256']==manifest_sha
                counts=comparison['comparisons']
                assert counts['sessions']==n and counts['turns']==counts['speaker_time_normalized']
            else:
                key={'ami-sdm':'ami-sdm','ami-ihm':'ami-ihm-mix','nsf':'notsofar1-small-sdm'}[suffix]
                comparison=json.loads((BASE/'evidence/inputs/dicow-reference-comparison.json').read_bytes())[key]
                assert comparison['cutset_sha256']==manifest_sha
                counts=comparison['comparisons']['normalized']
                assert counts['matched']==comparison['segments'] and not (counts['official_only'] or counts['reconstructed_only'])
        if rep is not None:
            if mask:
                provenance=json.loads((second/'mask-origin.json').read_text())
                proof=Path(provenance['source_command'])
                assert 'diarizen-independent/bin/python' in proof.read_text()
                assert file_hash(proof)==provenance['source_command_sha256']
                assert file_hash(Path(provenance['manifest']))==provenance['manifest_sha256']
                assert json.loads((second/'cutsets.json').read_text())['diar']==provenance['manifest_sha256']
            if status=='AWAITING_INDEPENDENT_RUN':
                status='FULLY_REPRODUCED' if abs(rep-t)<=.1 else 'INDEPENDENT_MISMATCH'
        note='Training repository beam=5 CTC=0.2.'
        if suffix.startswith('lsmix-'):
            note+=' Release preparation collects completed worker results in scheduler order. The frozen manifest fixes both runs\' evaluation order. The authors\' exact run order is unknown.'
        for measurement,location,repeat in [(val,folder,False),(rep,second,True)]:
            if measurement is not None:
                mask_path=predicted_path if direct else aligned_path
                layout=batch_layout(location,mask_path(suffix,repeat) if mask else reference_path(stem),mask)
                if not layout['order_matches']:
                    status='PROTOCOL_UNVERIFIED'
                    note+=f" {location.name} retained {layout['matching_batches']}/{layout['expected_batches']} original ordered speaker pairs."
        if status=='FULLY_REPRODUCED' and suffix in ('ami-ihm','ami-sdm'):
            tag='diar-direct' if direct else ('diar' if mask else 'oracle')
            agreement=BASE/'evidence/inputs'/f'dicow-{suffix}-{tag}-native-paired.json'
            if not agreement.is_file():
                status='PROTOCOL_UNVERIFIED'
                note+=' Awaiting comparison with the published EMMA scorer for both runs.'
            else:
                pair=json.loads(agreement.read_bytes())
                assert pair['runs']==[folder.name,second.name] and len(pair['rows'])==n
                assert all(abs(100*s['errors']/s['length']-v)<1e-9 for s,v in zip(pair['totals'],(val,rep),strict=True))
        if mask and not direct and (val is not None or rep is not None):
            status='PROTOCOL_UNVERIFIED'
            note+=' The retained run mapped predicted speaker IDs to reference speakers before decoding. The release reads direct RTTM labels.'
        add('dicow',corpus,condition+' tcpWER, 5 s collar','tcpWER_percent',t,val,status,folder.name,
            second.name if rep is not None else '',independent_value=rep,
            notes=note)
def write_csv(path, records):
    with NamedTemporaryFile(mode='w', newline='', dir=path.parent, delete=False, encoding='utf-8') as stream:
        temporary = Path(stream.name)
        try:
            writer = csv.DictWriter(stream, fieldnames=records[0], lineterminator='\n')
            writer.writeheader()
            writer.writerows(records)
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    temporary.chmod(0o644)
    temporary.replace(path)

# Independent audit 2026-11-28 (audit/*/FINDINGS.md): a PASS that rests on a deviation from the release whose equivalence was shown
# on samples only is PROVISIONAL, never PASS, until the named evidence covers the whole condition (audit/REMEDIATION.md).
AUDIT_PROVISIONAL = {
    'dicow': ('Not measured by the official path: the stored values come from locally modified trees under torch 2.8.0 (history). '
              'The untouched official tree in the pinned torch 2.7.0 installations is the baseline path (user directive 2026-11-28 '
              '§9); the condition is measured only by its whole-condition official decodes in installations a and b.', 'dicow-official-full'),
    'diarizen': ('Every scored run uses inference batch 4, while config.toml sets batch_size 32, which fits this GPU alone, so the '
                 'change is not hardware-forced; equivalence was shown on 8 recordings only (audit/machinery/FINDINGS.md M9). '
                 'Resolved only by batch-32 runs of the whole condition in both installations.', 'diarizen-batch32-full'),
    'dixtral': ('The official decode launches torchrun with 8 processes (scripts/submit_slurm.sh) at per-device eval batch 2; one process '
                'decodes here (audit/asr/FINDINGS.md M6). Resolved only by the rank-by-rank control AND a real 8-process torchrun of the '
                'official data path (sampler, per-rank batches, padding, gather): rank emulation alone is not enough.', 'dixtral-launcher-control'),
    'nemotron': ("Every scored run passes max_batch_dur=3000 instead of the card's default 36000; equivalence was shown on one "
                 '4-meeting batch only (audit/notready/FINDINGS.md N1). Resolved only by the card\'s command on the whole condition in '
                 'both stacks (PROTOCOL.md "Nemotron: the card\'s command on a 16 GB GPU").', 'nemotron-card-command'),
}


def resolving_evidence(row, evidence_name):
    """(file, name, producing tool) of every record that must show a whole-condition pass; tool None (no producer) is never met."""
    tools = {'dicow-official-full': 'tools/dicow_official_full.py', 'dicow-official-full-b': 'tools/dicow_official_full.py',
             'dixtral-launcher-control': 'tools/dixtral_launcher_control.py', 'dixtral-torchrun-data-path': 'tools/dixtral_torchrun_record.py', 'dicow-official-diarizen-driver': 'tools/dicow_official_diar.py', 'dicow-official-diarizen-driver-b': 'tools/dicow_official_diar.py'}
    names = {'dicow': ['dicow-official-full', 'dicow-official-full-b'] + (['dicow-official-diarizen-driver', 'dicow-official-diarizen-driver-b'] if 'DiariZen' in row['condition'] else []),
             'diarizen': ['diarizen-batch32-full', 'diarizen-batch32-full-b'], 'nemotron': ['nemotron-card-command-cu13', 'nemotron-card-command-cu12'],
             'dixtral': ['dixtral-launcher-control', 'dixtral-torchrun-data-path']}
    return [(BASE/'evidence/inputs'/f"{n}-{row['evidence']}.json", n, tools.get(n)) for n in names.get(row['model'], [evidence_name])]

def audit_resolved(row, evidence_name):
    """True only if every resolving record exists, was written by its producing tool at its current version, names this
    condition's scored run (and installation), and passed on the whole condition: a positive recording count equal to the
    condition's count and to the scored run's own count (score.json), with every record it binds (evidence_sha256) unchanged."""
    digest = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    score = BASE/'.artifacts/outputs'/(row['evidence'] or '\0')/'score.json'
    scored = json.loads(score.read_bytes()) if row['evidence'] and score.is_file() else {}
    count = scored.get('recordings', scored.get('cuts'))
    if row['model'] == 'dicow':  # the registered condition's count (dicow_runs.conditions), not the modified-tree folder's (integrity gate 2026-11-30)
        count = next((c[2] for c in conditions if c[0] == row['dataset']), None)
    for path, name, tool in resolving_evidence(row, evidence_name):
        if not (count and tool and path.is_file() and (BASE/tool).is_file()):
            return False
        try:
            record, side = json.loads(path.read_bytes()), ('b' if name.endswith('-b') else 'a')
            if not isinstance(record, dict):
                raise ValueError('not a JSON object')
        except ValueError:  # an unreadable resolving record resolves nothing (re-audit P2B-m4, P2B2-m1)
            return False
        if not (record.get('passed') is True and record.get('whole_condition') is True and record.get('tool_sha256') == digest(BASE/tool)
                and record.get('run', record.get('scored_run')) == row['evidence'] and type(n := record.get('recordings')) is int and n > 0
                and n == record.get('condition_recordings') == count and record.get('installation', side) == side and record.get('n_differing', 0) == 0
                and (not name.startswith('dicow') or record.get('evidence_sha256'))
                and all((BASE/f).is_file() and digest(BASE/f) == h for f, h in record.get('evidence_sha256', {}).items())):
            return False
    return True


for row in rows:  # fail-closed: no modified or deviating path keeps a PASS without its resolving evidence
    entry = AUDIT_PROVISIONAL.get(row['model'])
    if entry and row['status'] == 'FULLY_REPRODUCED' and not audit_resolved(row, entry[1]):
        row['status'] = 'PROVISIONAL'
        row['notes'] = ' '.join(filter(None, (row['notes'], 'PROVISIONAL (independent audit 2026-11-28): ' + entry[0])))


# Notes that do not change a status.
for row in rows:
    if row['model'] == 'nemotron' and row['dataset'].startswith('AliMeeting') and 'near' in (row['dataset'] + row['condition']).lower():
        row['notes'] = ' '.join(filter(None, (row['notes'], 'Judgment-dependent input (audit/notready/FINDINGS.md N2): the headset mix is '
                                              'built here as the equal-weight mean of the near-field channels; the card does not publish '
                                              'how its mix was made.')))

# DiCoW (user directive 2026-11-28 §9 DiCoW): the untouched official tree in the pinned torch 2.7.0 installations is the baseline
# path itself. Where audit_resolved() accepts both official whole-condition records (installations a and b, one src/main.py
# process each, tools/dicow_official_full.py), environment A and B values ARE those two official decodes, and the status follows
# from them alone. The modified-tree values stay in the notes as history and can no longer make a condition PASS; until both
# official records exist the condition stays PROVISIONAL (loop above), with the official installation-a value noted if present.
DICOW_COMMIT = json.loads((BASE/'locks/sources.json').read_bytes())['ts-asr']['commit']
for row in rows:
    if row['model'] != 'dicow' or not row['evidence']:
        continue
    official = {}
    for name in ('dicow-official-full', 'dicow-official-full-b'):
        path = BASE/'evidence/inputs'/f"{name}-{row['evidence']}.json"
        try:
            official[name] = json.loads(path.read_bytes()) if path.is_file() else None
            if official[name] is not None and not isinstance(official[name], dict):
                raise ValueError('not a JSON object')
        except ValueError:  # unreadable: the row cannot be resolved (re-audit P2B-m4, P2B2-m1)
            official[name] = 'unreadable'
    history = (f"Modified-tree measurement, history only (not the baseline path): A {row['observed']}, B {row['independent_observed']} "
               f"({row['evidence']}, {row['independent'] or 'no B folder'}).")
    check = dicow_official_evidence(row['evidence'], DICOW_COMMIT) if audit_resolved(row, 'dicow-official-full') else None
    if check and check['problems']:  # amendment v3 (re-audit DC-M1/M2): any gap in the official evidence keeps the row from PASS
        row['status'] = 'PROVISIONAL'
        row['notes'] = ' '.join(filter(None, (row['notes'], history, 'PROVISIONAL (official evidence incomplete, '
                                              'tools/publish_protocol_audit.dicow_official_evidence): ' + '; '.join(check['problems'][:4]))))
    elif check:
        a, b, t, tol = check['a'], check['b'], row['published'], row['absolute_tolerance']
        eight = [check['eight_a'], check['eight_b']]
        inside_a, inside_b, inside_8 = abs(a-t) <= tol, abs(b-t) <= tol, all(abs(v-t) <= tol for v in eight)
        row.update(observed=a, delta=a-t, independent_observed=b, independent_minus_published=b-t, independent_minus_first=b-a,
                   first_within_tolerance=inside_a, independent_within_tolerance=inside_b, independent='dicow-official-full-b-'+row['evidence'],
                   status=('FULLY_REPRODUCED' if inside_a and inside_b and inside_8 else 'SCORE_MISMATCH' if inside_a and inside_b
                           else 'INDEPENDENT_MISMATCH' if inside_a else 'SCORE_MISMATCH'),
                   notes=' '.join(filter(None, (f"Official tree, whole condition in one process: installation a {a}, installation b {b}; "
                                                f"under the release's 8-process batching a {eight[0]}, b {eight[1]} "
                                                f"(evidence/inputs/dicow-official-full[-b]-{row['evidence']}.json, dicow-launcher-batch[-b]-{row['evidence']}.json)"
                                                + ('' if inside_8 else ': an 8-process value is outside the tolerance') + '.', history))))
    elif not check:
        first = official['dicow-official-full']
        done_a = bool(isinstance(first, dict) and first.get('passed') is True and first.get('whole_condition') is True)
        unreadable = [n for n, v in official.items() if v == 'unreadable']
        row['notes'] = ' '.join(filter(None, (row['notes'], history, f"Official installation a (whole condition, one process): "
                                              f"{first['tcpWER_percent']}; " + ('installation b record unreadable.' if unreadable else 'awaiting installation b.')
                                              if done_a else '', f"Unreadable official record(s): {', '.join(unreadable)}." if unreadable else '')))


# DiariZen (user directive 2026-11-28 "Official Implementation First"): the official setting is the checkpoint's own config.toml
# (inference batch 32), run without the --diarizen-batch override by recipes/remediation_diarizen_batch32.sh in both installations.
# When both whole-condition runs exist, they ARE the A and B measurement (official dscore, every recording and input hash checked
# by diarizen_score), and the status follows from them alone; the batch-4 values stay in the notes as history only.
DIARIZEN_B32_ENV = {'a': 'diarizen-gpu', 'b': 'diarizen-independent'}
def diarizen_b32(model, corpus, n):
    found = []
    for side, folder in (('a', f'{model}-b32-{corpus}'), ('b', f'{model}-independent-b32-{corpus}')):
        command = OUT/folder/'command.json'
        if not command.is_file():
            return None
        argv = json.loads(command.read_text())
        if (Path(argv[0]) != ROOT/'env'/DIARIZEN_B32_ENV[side]/'bin/python' or not argv[1].endswith('recipes/ami.py')
                or argv[2:4] != [model, corpus] or '--diarizen-batch' in argv or Path(argv[4]).resolve() != (OUT/folder).resolve()):
            return None
        value = diarizen_score(folder, corpus, n)
        if value is None:
            return None
        found.append((folder, value))
    return found
for row in rows:
    if row['model'] != 'diarizen':
        continue
    model = 'diarizen' if row['checkpoint'] == HUB['diarizen']['revision'] else 'diarizen-v2'
    entry = [s for s in diarizen_sets if s[0] == row['dataset']]
    if not entry or entry[0][1] not in ('sdm', 'alimeeting', 'nsf', 'msdwild', 'voxconverse'):
        continue
    _, corpus, n, *_ = entry[0]
    official = diarizen_b32(model, corpus, n)
    if not official:
        continue
    (fa, a), (fb, b) = official
    t, tol = row['published'], row['absolute_tolerance']
    inside_a, inside_b = abs(a-t) <= tol, abs(b-t) <= tol
    history = (f"Batch-4 measurement, history only (not the official setting): A {row['observed']}, B {row['independent_observed']} "
               f"({row['evidence']}, {row['independent'] or 'no B folder'}).")
    kept = ' '.join(x for x in (row['notes'] or '').split('PROVISIONAL (independent audit 2026-11-28): ')[:1] if x).strip()
    row.update(observed=a, delta=a-t, independent_observed=b, independent_minus_published=b-t, independent_minus_first=b-a,
               first_within_tolerance=inside_a, independent_within_tolerance=inside_b, evidence=fa, independent=fb,
               status='FULLY_REPRODUCED' if inside_a and inside_b else 'INDEPENDENT_MISMATCH' if inside_a else 'SCORE_MISMATCH',
               notes=' '.join(filter(None, (kept, f"Official setting (config.toml batch 32, no override), whole condition: installation a "
                                                  f"{a} ({fa}), installation b {b} ({fb}).", history))))


# Nemotron (user directive 2026-11-28 "Official Implementation First"): the official evaluation is the model card's command
# (default max_batch_dur), run by tools/nemo_card_full_runs.py in both pinned stacks (cu13 = A, cu12 = B), with PyTorch's allocator
# where the card's batches fit and the unified-memory allocator where they do not (gated there by the smoke test, controls,
# feature equivalence and the representative run). A record counts only if that tool, at its current version, marked it passed:
# exit 0, no resource guard, a score written, the allocator proven active. When both stacks have one, they ARE the measurement;
# the max_batch_dur=3000 values stay in the notes as history only.
NEMO_CARD_TOOL = hashlib.sha256((BASE/'tools/nemo_card_full_runs.py').read_bytes()).hexdigest()
NEMO_COUNT = {'sdm': 16, 'ihm': 16, 'ali-far': 20, 'ali-near': 20, 'nsf-sc': 160, 'nsf-mhm': 160}
def nemo_card(stack, channel, latency):
    for mode in ('card-default', 'card-managed'):
        path = BASE/'evidence/inputs'/f'nemotron-card-{mode}-{stack}-{channel}-{latency}.json'
        if not path.is_file():
            continue
        record = json.loads(path.read_bytes())
        score = record.get('score') or {}
        if (record.get('passed') is True and record.get('tool_sha256') == NEMO_CARD_TOOL and record.get('mode') == mode
                and record.get('spec') == f'{stack}:{channel}:{latency}' and record.get('allocator_active') is True
                and (record.get('monitor') or {}).get('exit_code') == 0 and not (record.get('monitor') or {}).get('stopped_by_guard')
                and score.get('recordings') == NEMO_COUNT[channel]):
            return path, record
    return None
for row in rows:
    if row['model'] != 'nemotron' or not nemo_datasets.get(row['dataset']):
        continue
    channel, latency = nemo_datasets[row['dataset']], row['condition'].split()[0]
    a, b = nemo_card('cu13', channel, latency), nemo_card('cu12', channel, latency)
    if not (a and b) or row['metric'] not in a[1]['score'] or row['metric'] not in b[1]['score']:
        continue
    va, vb, t, tol = a[1]['score'][row['metric']], b[1]['score'][row['metric']], row['published'], row['absolute_tolerance']
    inside_a, inside_b = abs(va-t) <= tol, abs(vb-t) <= tol
    history = (f"max_batch_dur=3000 measurement, history only (not the card's command): A {row['observed']}, B {row['independent_observed']} "
               f"({row['evidence']}, {row['independent'] or 'no B folder'}).")
    kept = ' '.join(x for x in (row['notes'] or '').split('PROVISIONAL (independent audit 2026-11-28): ')[:1] if x).strip()
    row.update(observed=va, delta=va-t, independent_observed=vb, independent_minus_published=vb-t, independent_minus_first=vb-va,
               first_within_tolerance=inside_a, independent_within_tolerance=inside_b,
               evidence=f"nemo-card-{a[1]['mode']}-cu13-{channel}-{latency}", independent=f"nemo-card-{b[1]['mode']}-cu12-{channel}-{latency}",
               status='FULLY_REPRODUCED' if inside_a and inside_b else 'INDEPENDENT_MISMATCH' if inside_a else 'SCORE_MISMATCH',
               notes=' '.join(filter(None, (kept, f"Card command (default max_batch_dur), whole condition: cu13 {va} ({a[1]['allocator']}, "
                                                  f"{a[0].relative_to(BASE)}), cu12 {vb} ({b[1]['allocator']}, {b[0].relative_to(BASE)}).", history))))


# A metric is one CSV row. A reproduction unit requires all metrics for its condition.
if args.model:
    def identifier(row):
        return tuple(row[key] for key in ('model','checkpoint','dataset','condition','metric'))
    current={identifier(row):row for row in rows}
    assert len(current)==len(rows) and {r['model'] for r in rows}==set(args.model)
    with (BASE/'evidence/results.csv').open() as stream:
        previous=list(csv.DictReader(stream))
    old_ids = {identifier(row) for row in previous if row['model'] in args.model}
    assert old_ids <= current.keys(), 'A targeted update cannot remove existing metrics.'
    merged=[]
    for row in previous:
        if row['model'] in args.model:
            merged.append(current[identifier(row)])
        else:
            for field in ('observed','independent_observed'):
                if row[field]=='':
                    row[field]=None
            merged.append(row)
    merged.extend(row for key,row in current.items() if key not in old_ids)
    rows=merged
summary=[]
for model in models:
    subsets={}
    for row in rows:
        if row['model']==model:
            key=(row['checkpoint'],row['dataset'],row['condition'])
            subsets.setdefault(key,[]).append(row)
    complete=sum(all(r['status']=='FULLY_REPRODUCED' for r in group) for group in subsets.values())
    blocked=sum(any(r['status']=='BLOCKED' for r in group) for group in subsets.values())
    mismatched=sum(any(r['status'] in ('SCORE_MISMATCH','INDEPENDENT_MISMATCH') for r in group) for group in subsets.values())
    pending=sum(any(r['status'] in ('NOT_EVALUATED','AWAITING_INDEPENDENT_RUN','AWAITING_PRIMARY_RUN','AWAITING_NATIVE_BENCHMARK') for r in group) for group in subsets.values())
    unverified=sum(any(r['status']=='PROTOCOL_UNVERIFIED' for r in group) for group in subsets.values())
    summary.append(dict(model=model,units=len(subsets),units_with_any_full_split_measurement=sum(
        any(r['observed'] is not None or r['independent_observed'] is not None for r in group) for group in subsets.values()),
        units_with_all_metrics_measured_twice=sum(all(r['observed'] is not None and r['independent_observed'] is not None
            for r in group) for group in subsets.values()),
        fully_reproduced_units=complete,has_fully_reproduced_unit=bool(complete),all_tracked_units_fully_reproduced=bool(subsets and complete==len(subsets)),
        blocked_units=blocked,mismatched_units=mismatched,protocol_unverified_units=unverified,pending_units=pending,
        paper_or_release_status='BLOCKED' if blocked else 'ALL_TRACKED_UNITS_REPRODUCED' if complete==len(subsets) and subsets else 'NOT_DEMONSTRATED',
        model_status='FULLY_REPRODUCED' if complete==len(subsets) and subsets else 'PARTIALLY_REPRODUCED' if complete
                     else 'BLOCKED' if blocked==len(subsets) and subsets else 'NOT_REPRODUCED'))
model_names = dict(community='Community-1', diarizen='DiariZen', dicow='DiCoW', nemotron='Nemotron',
                   lseend='LS-EEND', moss='MOSS', spatex='SPATEX', dixtral='Dixtral',
                   phasecoder='PhaseCoder', arraydps='ArrayDPS')
nine = [m for m in summary if m['model'] != 'arraydps']
successful = [m for m in summary if m['has_fully_reproduced_unit']]
details = ', '.join(f"{model_names[m['model']]} {m['fully_reproduced_units']}개" for m in successful)
count = sum(m['fully_reproduced_units'] for m in summary)
total_units = sum(m['units'] for m in summary)
complete_models = sum(m['all_tracked_units_fully_reproduced'] for m in summary)
measured = sum(m['units_with_any_full_split_measurement'] for m in summary)
measured_twice = sum(m['units_with_all_metrics_measured_twice'] for m in summary)
nine_counts = [sum(m[key] for m in nine) for key in ('units', 'units_with_any_full_split_measurement',
               'units_with_all_metrics_measured_twice', 'fully_reproduced_units')]
intro = (f"**전체 {total_units}개 조건에서 {count}개({100*count/total_units:.2f}%)가 엄격 기준을 충족했습니다.** "
         f"11월 26일 23시 07분의 20개 대비 {count-20:+d}개입니다. {details}. "
         f"전체 분할에서 지표를 하나 이상 측정한 조건은 {measured}개, 두 환경에서 모든 지표를 측정한 조건은 {measured_twice}개입니다. "
         f"ArrayDPS 제외 9종의 {nine_counts[0]}개 조건에서는 각각 {nine_counts[1]}개 측정, {nine_counts[2]}개 독립 측정, {nine_counts[3]}개 통과입니다. "
         f"모든 추적 조건을 통과한 모델은 {len(summary)}종 중 {complete_models}종입니다. "
         f"[전체 지표 {len(rows)}개](evidence/results.csv)")
report = BASE/'REPORT.md'
content = report.read_text()
start = '<!-- reproduction-summary -->'
end = '<!-- /reproduction-summary -->'
assert content.count(start) == content.count(end) == 1
before, _, after_start = content.partition(start)
_, _, after = after_start.partition(end)
assert end not in before and start not in after
counts = representative_table(rows,summary,BASE/'evidence')
master = master_units(rows,ROOT)
assert len(master)==total_units and sum(r['status']=='PASS' for r in master)==count
assert sum(r['full_split_value_available'] for r in master)==measured
assert sum(r['all_metrics_in_both_runs'] for r in master)==measured_twice
updated = before + start + '\n' + intro + '\n\n' + '\n'.join(counts) + '\n\n' + (
    '실측값과 차이의 슬래시 양쪽은 각각 첫 실행과 독립 실행입니다. Measured는 전체 분할에서 지표를 하나 이상 얻은 조건 수이며, '
    'SPATEX 재생성 장면과 Dixtral 개별 문항 등 프로토콜 미확인 측정도 포함합니다. Independent는 두 환경에서 모든 지표를 얻은 조건 수입니다. '
    '모델 상태는 통과한 조건의 범위를 나타내며, 일부 조건의 필수 자산 부족은 전체 표에 별도로 표시합니다. '
    '[149개 조건의 Master Evaluation Table](evidence/master-evaluation.csv)\n') + end + after
figure_start='<!-- spatex-figure2 -->'
figure_end='<!-- /spatex-figure2 -->'
if figure_start in updated:
    assert updated.count(figure_start)==updated.count(figure_end)==1
    table=['| 방향 단서 오차 | 지표 | 저자 공개값 | 첫 실행 | 차이 | 독립 실행 | 차이 |',
           '|---:|---|---:|---:|---:|---:|---:|']
    for angle in (0,5,10,15):
        condition='4ch fixed'+(f', absolute DOA cue error {angle} deg' if angle else '')
        signal='reference_scale_invariant_signal_noise_ratio_i' if angle else 'Figure2_reference_SI_SNRi_dB'
        for key,label in [(signal,'SI-SNRi (dB)'),('DOA_drift_deg','출력과 정답의 방향 차이 (°)')]:
            row,=(r for r in rows if r['model']=='spatex' and r['condition']==condition and r['metric']==key)
            target=float(row['published'])
            cells=[]
            for field in ('observed','independent_observed'):
                if row[field] is None:
                    cells.extend(('대기','—'))
                else:
                    value=float(row[field])
                    cells.extend((f'{value:.5f}',f'{value-target:+.5f}'))
            table.append(f'| {angle}° | {label} | {target:.5f} | '+' | '.join(cells)+' |')
    prefix,figure=updated.split(figure_start)
    _,suffix=figure.split(figure_end)
    updated=prefix+figure_start+'\n'+'\n'.join(table)+'\n'+figure_end+suffix
# All tables or none (2026-11-29): a check failing inside publish_protocol after the first files are written restores every output
# to its bytes before this run, so a failed build never leaves a partly updated, inconsistent set of tables.
OUTPUTS = [BASE/p for p in ('evidence/results.csv', 'evidence/model-status.csv', 'evidence/master-evaluation.csv',
                            'master_evaluation.csv', 'official_protocol_manifest.json', 'root_cause_report.md', 'evidence/diagnostic-results.csv')]
before_outputs = {p: p.read_bytes() if p.is_file() else None for p in OUTPUTS}
try:
    write_csv(BASE/'evidence/results.csv', rows)
    write_csv(BASE/'evidence/model-status.csv', summary)
    write_csv(BASE/'evidence/master-evaluation.csv',master)
    publish_protocol(rows,master)
    if not args.model or 'phasecoder' in args.model:
        diagnostic_rows = export_diagnostics(BASE/'evidence')
except BaseException:
    for p, data in before_outputs.items():
        if data is None:
            p.unlink(missing_ok=True)
        elif not p.is_file() or p.read_bytes() != data:
            with NamedTemporaryFile(dir=p.parent, delete=False) as stream:
                stream.write(data)
            Path(stream.name).chmod(0o644)
            Path(stream.name).replace(p)
    raise
if updated!=content:
    report.write_text(updated)
print(len(rows), 'metric rows')
if not args.model or 'phasecoder' in args.model:
    print(diagnostic_rows, 'diagnostic metric rows')
