"""Compare the release's manifest-region counting to the original export and native inference logs."""
import argparse
import csv
from collections import Counter
from functools import lru_cache
import hashlib
import inspect
import json
import math
from pathlib import Path
import re

import soundfile as sf
from nemo.collections.asr.metrics.der import _count_speakers_in_manifest_region
from nemo.collections.asr.parts.utils.diarization_utils import get_num_of_spk_from_labels
from nemo.collections.asr.parts.utils.speaker_utils import labels_to_supervisions, rttm_to_labels

base = Path(__file__).resolve().parents[1]
root = (base / '.artifacts').resolve()
evidence = base / 'evidence/inputs'
fields = ('spkcache_len', 'fifo_len', 'chunk_len', 'chunk_right_context', 'spkcache_update_period')
channels = {'AliMeeting Test Near':'ali-near', 'AliMeeting Test Far':'ali-far', 'NOTSOFAR1 SC':'nsf-sc',
            'NOTSOFAR1 MHM':'nsf-mhm', 'AMI Test MHM':'ihm', 'AMI Test SDM':'sdm'}


def read(path):
    return json.loads(path.read_bytes())


@lru_cache(None)
def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def control():
    labels = ['0.0 1.0 before', '1.0 1.25 x', '1.1 1.2 y', '2.0 2.1 after']
    full = get_num_of_spk_from_labels(labels)
    annotation = labels_to_supervisions(labels, 'control')
    region = _count_speakers_in_manifest_region(annotation, {'offset':1., 'duration':1.})
    empty = _count_speakers_in_manifest_region(annotation, {'offset':1., 'duration':0.})
    assert (full, region, empty) == (4, 2, 0)
    return dict(labels=labels, offset=1, duration=1, previous_count=full, native_count=region, zero_duration=empty)


def config_table():
    text = (root/'models/nemotron/README.md').read_text().split('Here are recommended configurations', 1)[1].split('> [!Note]', 1)[0]
    return {p[1].split()[0]:dict(zip(fields,map(int,p[2:]),strict=True))
            for line in text.splitlines() if (p:=[s.strip() for s in line.strip().strip('|').split('|')]) and len(p)==7 and p[1].endswith(' s')}


def corpus_manifests():
    output = {}
    for row in read(root/'data/ami/manifest.json'):
        output[row['channel'],row['session']] = dict(file=root/'data/ami'/row['file'],sha256=row['sha256'],
            ref=root/'src/forced/AMI/test'/(row['session']+'.rttm'),frames=row['frames'])
    for fname in ('manifest.json','ali-mhm.json','mhm.json'):
        selected = {'manifest.json':{'nsf-sc','ali-far'}, 'ali-mhm.json':{'ali-near'}, 'mhm.json':{'nsf-mhm'}}[fname]
        for row in read(root/'data/nemotron-eval'/fname):
            if row['condition'] not in selected:
                continue
            key=row['condition'],row['session']
            assert key not in output
            output[key] = dict(file=Path(row['file']),sha256=row['sha256'],ref=Path(row['ref']),frames=row['frames'])
            assert sha(Path(row['ref']).resolve())==row['reference_sha256']
    return output


@lru_cache(None)
def speaker_counts(path,uid,start,end,hyp):
    labels=rttm_to_labels(str(path))
    supers=labels_to_supervisions(labels, uid, audio_end=end if hyp else None)
    return (get_num_of_spk_from_labels(labels),
            _count_speakers_in_manifest_region(supers, {'offset':start,'duration':end-start}))


def check_run(name, corpus, stream, expected):
    folder=root/'outputs'/name
    command=read(folder/'command.json')
    flags=dict(arg.split('=',1) for arg in command[2:])
    assert all(int(flags[k])==v for k,v in stream.items()) and int(flags['chunk_left_context'])==0
    assert flags['precision']=='bf16' and flags['collar']=='0' and flags['ignore_overlap']=='false'
    manifest=folder/'audio.jsonl'
    rows={}
    sources=Counter()
    for line in manifest.read_bytes().splitlines():
        row=json.loads(line)
        wav=Path(row['audio_filepath'])
        uid=wav.stem
        assert uid not in rows and row['offset']==0 and 'uem_filepath' not in row
        src=expected[corpus,uid]
        audio=wav.resolve()
        ref=Path(row['rttm_filepath']).resolve()
        assert src['file'].resolve()==audio and src['ref'].resolve()==ref
        assert sha(audio)==src['sha256']
        info=sf.info(str(audio))
        assert info.frames==src['frames'] and info.samplerate==16000 and info.frames/16000==row['duration']
        hyp=folder/'rttm'/(uid+'.rttm')
        counts=[speaker_counts(p,uid,0,row['duration'],side) for p,side in ((ref,False),(hyp,True))]
        rows[uid]=dict(audio_sha256=sha(audio),reference_sha256=sha(ref),hypothesis_sha256=sha(hyp),
                       reference=counts[0][1],prediction=counts[1][1],
                       whole_rttm_reference=counts[0][0],whole_rttm_prediction=counts[1][0])
        sources[info.channels,sha(audio)]+=1
    result=read(folder/'score.json')
    errors=[abs(r['reference']-r['prediction']) for r in rows.values()]
    n=len(rows)
    hits=errors.count(0)
    reported=read(evidence/(name+'-native-score.json'))
    log=root/'logs'/(name+'.log')
    assert sha(log)==reported['raw_inference_log_sha256']
    text=log.read_text(errors='replace').split(f'Evaluating the model on the {n} audio segments...',1)[1]
    match=re.search(r'Spk\. Count Acc\.\s+([\d.]+)\s*\| Spk\. Count MAE:\s+([\d.]+)',text)
    sca,mae=hits/n,sum(errors)/n
    assert math.isclose(sca,float(match[1]),abs_tol=.00005001) and math.isclose(mae,float(match[2]),abs_tol=.00005001)
    return dict(raw_environment=command[0],command_sha256=sha(folder/'command.json'),log_sha256=sha(log),
                manifest_sha256=sha(manifest),streaming=stream,feature_budget_seconds=float(flags['max_batch_dur']),
                channels_on_disk=sorted({ch for ch,_ in sources}),distinct_audio_hashes=len(sources),sessions=n,
                correct=hits,absolute_errors=sum(errors),native_SCA_percent=100*sca,native_MAE=mae,
                changed_session_counts=[uid for uid,r in rows.items() if (r['reference'],r['prediction'])!=
                                        (r['whole_rttm_reference'],r['whole_rttm_prediction'])],
                export_minus_native=[result['SCA_percent']-100*sca,result['speaker_count_MAE']-mae],rows=rows)


def main(pilot):
    official = root/'src/nemotron/nemo/collections/asr/metrics/der.py'
    assert sha(Path(inspect.getfile(_count_speakers_in_manifest_region)))==sha(official)
    protocol=config_table()
    assert len(protocol)==4
    manifest=corpus_manifests()
    ledger=list(csv.DictReader((base/'evidence/results.csv').open()))
    matrix=[]
    recordings={}
    for row in ledger:
        if row['model']!='nemotron' or row['metric']!='DER_percent' or not row['observed']:
            continue
        if pilot and (row['dataset'],row['condition'])!=('AMI Test SDM','0.32 s'):
            continue
        names=[row[key] for key in ('evidence','independent') if row[key]]
        runs=[check_run(name,channels[row['dataset']],protocol[row['condition'].split()[0]],manifest) for name in names]
        different_hypotheses={}
        if len(runs)==2:
            a,b=runs
            assert a['rows'].keys()==b['rows'].keys() and a['raw_environment']!=b['raw_environment']
            for uid,primary in a['rows'].items():
                repeat=b['rows'][uid]
                for field in ('audio_sha256','reference_sha256','reference','whole_rttm_reference'):
                    assert primary[field]==repeat[field],(uid,field)
                if primary!=repeat:
                    different_hypotheses[uid]=repeat
            assert all(not (root/'outputs'/names[0]/'rttm'/(uid+'.rttm')).samefile(
                root/'outputs'/names[1]/'rttm'/(uid+'.rttm')) for uid in a['rows'])
        records=runs[0]['rows']
        mismatches=[uid for uid,r in records.items() if r['reference']!=r['prediction']]
        recordings[names[0]]=records
        for run in runs:
            del run['rows']
        metrics={r['metric']:dict(published=float(r['published']), delta=float(r['delta']), tolerance=float(r['absolute_tolerance']),
                                  status=r['status']) for r in ledger if tuple(r[k] for k in ('model','condition','dataset'))==
                 tuple(row[k] for k in ('model','condition','dataset'))}
        matrix.append(dict(dataset=row['dataset'],latency=row['condition'],runs=dict(zip(names,runs,strict=True)),
                           metrics=metrics,count_error_sessions=mismatches,independent_recording_differences=different_hypotheses))
    assert len(matrix)==(1 if pilot else 24)
    report=dict(official_der_source_sha256=sha(official),control=control(),matrix=matrix,recordings=recordings)
    dest=evidence/('nemo-count-region-'+('pilot' if pilot else 'matrix')+'.json')
    temp=dest.with_suffix('.pending')
    temp.write_text(json.dumps(report,indent=2)+'\n')
    temp.replace(dest)
    print(len(matrix),sum(len(r['runs']) for r in matrix),sum(len(s['changed_session_counts']) for r in matrix for s in r['runs'].values()),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pilot',action='store_true')
    main(parser.parse_args().pilot)
