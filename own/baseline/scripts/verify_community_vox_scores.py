"""Check each VoxConverse Community-1 score with NIST and compare independent acoustic runs."""
import argparse
from decimal import Decimal,ROUND_HALF_UP
import gzip
from io import TextIOWrapper
from pathlib import Path
import re
import tempfile
import zipfile

from common.file_hash import sha256_file
from experiments.beyond_der_ami_analysis import nist_score
from scripts.community_vox_trial import ROOT, SOURCE, freeze, read


def verify(directory):
    trial=read(directory/'trial.json')
    report=read(directory/'score.json')
    source=read(SOURCE)
    release=source['sources']['test']['files']
    if (sha256_file(SOURCE)!=trial['audio_source_sha256'] or report['trial_sha256']!=sha256_file(directory/'trial.json')
            or set(report['sessions'])!=set(release) or set(trial['sessions'])!=set(release) or len(release)!=232):
        raise ValueError('Incomplete or different original evaluation')
    comp={'total':'reference_speaker_seconds','missed detection':'miss_seconds',
          'false alarm':'false_alarm_seconds','confusion':'confusion_seconds'}
    archive=ROOT/'annotations.zip'
    if sha256_file(archive)!=source['annotations_sha256']:
        raise ValueError('Different original annotation archive')
    totals={key:0. for key in comp.values()}
    rows={}
    with tempfile.TemporaryDirectory() as tmp:
        work=Path(tmp); packed=work/'nist.log.gz'
        with zipfile.ZipFile(archive) as refs, packed.open('wb') as file, gzip.GzipFile(filename='',fileobj=file,mode='wb',mtime=0) as compressed:
            with TextIOWrapper(compressed,encoding='utf-8') as log:
                for sid in trial['sessions']:
                    row=report['sessions'][sid]
                    path=directory/'meetings'/(sid+'.json')
                    hypothesis=read(path)
                    ref=work/(sid+'.rttm');uem=work/(sid+'.uem')
                    ref.write_bytes(refs.read(f"voxconverse-{trial['reference_revision']}/test/{sid}.rttm"))
                    if (sha256_file(ref)!=release[sid]['rttm_sha256'] or row['reference_sha256']!=sha256_file(ref)
                            or row['prediction_sha256']!=sha256_file(path)
                            or hypothesis['audio_sha256']!=release[sid]['audio_sha256']):
                        raise ValueError(f'Different scored input for {sid}')
                    uem.write_text(f"{sid} 1 0.0 {hypothesis['input_seconds']:.9f}\n")
                    native=nist_score(sid,hypothesis,ref,uem,work,log)
                    for value in totals:totals[value]+=native[value]
                    rows[sid]=dict(components=native,max_difference_seconds=max(
                        abs(native[key]-row['components'][kind]) for kind,key in comp.items()))
        native_der=100*(totals['miss_seconds']+totals['false_alarm_seconds']+totals['confusion_seconds'])/totals['reference_speaker_seconds']
        # md-eval prints the reference and three error components to milliseconds.
        result=dict(recordings=len(rows),sessions=rows,components=totals,DER_percent=native_der,
                    pyannote_DER_percent=report['DER_percent'],md_eval_sha256=sha256_file('vendor/dscore/scorelib/md-eval-22.pl'),
                    score_sha256=sha256_file(directory/'score.json'),max_component_difference_seconds=max(r['max_difference_seconds'] for r in rows.values()),
                    nist_log_sha256=sha256_file(packed))
        dest=directory/'nist.log.gz'
        if dest.exists():
            previous=read(directory/'nist.json')
            if sha256_file(dest)!=previous['nist_log_sha256']:
                raise ValueError('Stored NIST log changed')
            # md-eval prints a wall clock and temporary paths in the header.
            # Compare the measurements from this repeat with the first log.
            result['nist_log_sha256']=previous['nist_log_sha256']
            if previous!=result:
                raise ValueError('NIST replay differs from the saved measurements')
        else:
            with dest.open('xb') as output:output.write(packed.read_bytes())
    return result


def compare(cpu,gpu):
    trials=[read(d/'trial.json') for d in (cpu,gpu)]
    if (trials[0]['device']!='cpu' or trials[1]['device']!='cuda' or
            trials[0]['environment']==trials[1]['environment'] or trials[0]['sessions']!=trials[1]['sessions'][::-1] or
            any(trials[0][k]!=trials[1][k] for k in ('audio_source_sha256','reference_revision','target_DER_percent','model_sha256','uem','collar','skip_overlap','oracle_count'))):
        raise ValueError('Input, order or installation mismatch')
    native=[read(d/'nist.json') for d in (cpu,gpu)]
    scores=[read(d/'score.json') for d in (cpu,gpu)]
    order_evidence=[]
    for d,t,n,s in zip((cpu,gpu),trials,native,scores,strict=True):
        if (len(set(t['sessions']))!=232 or set(s['sessions'])!=set(t['sessions']) or
                set(n['sessions'])!=set(t['sessions']) or n['score_sha256']!=sha256_file(d/'score.json') or
                n['nist_log_sha256']!=sha256_file(d/'nist.log.gz') or s['trial_sha256']!=sha256_file(d/'trial.json')):
            raise ValueError(f'Incomplete source or scorer evidence for {d}')
        log = d.with_name(d.name+'.log')
        measured = []
        for line in log.read_text().splitlines():
            match = re.fullmatch(r'([a-z]+) (\d+) ([\d.]+)', line.strip())
            if match:
                sid, count, elapsed = match.groups()
                prediction = read(d/'meetings'/(sid+'.json'))
                if (len(prediction['segments']) != int(count)
                        or round(prediction['inference_seconds'], 3) != float(elapsed)):
                    raise ValueError(f'Acoustic execution log differs from saved output for {sid}')
                measured.append(sid)
        if measured != t['sessions']:
            raise ValueError(f'Acoustic execution order differs from the registered order for {d}')
        order_evidence.append(dict(log_sha256=sha256_file(log), sessions=measured))
    rows={}
    for sid in trials[0]['sessions']:
        p=[d/'meetings'/(sid+'.json') for d in (cpu,gpu)]
        audio=[read(f) for f in p]
        if any(s['sessions'][sid]['prediction_sha256']!=sha256_file(f) for s,f in zip(scores,p,strict=True)):
            raise ValueError(f'Changed acoustic output for {sid}')
        rows[sid]=dict(output_sha256=[sha256_file(f) for f in p],segment_sets_equal=audio[0]['segments']==audio[1]['segments'],
                       estimated_speakers=[s['sessions'][sid]['estimated_speakers'] for s in scores])
    values=[s['DER_percent'] for s in scores]
    expected=Decimal(trials[0]['target_DER_percent'])
    return dict(recordings=len(rows),native_DER_percent=values,nist_DER_percent=[r['DER_percent'] for r in native],
                differences_pp=[v-float(expected) for v in values],published_DER_percent=str(expected),
                reaches_card_precision=[Decimal(str(value)).quantize(expected,rounding=ROUND_HALF_UP)==expected for value in values],
                max_nist_component_difference_seconds=[r['max_component_difference_seconds'] for r in native],
                independent_installations=[v['environment'] for v in trials],
                execution_orders=order_evidence,sessions=rows)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    modes=p.add_subparsers(dest='mode',required=True)
    n=modes.add_parser('nist'); n.add_argument('directory',type=Path)
    comp=modes.add_parser('compare')
    for name in ('cpu','gpu','output'):comp.add_argument(name,type=Path)
    args=p.parse_args()
    if args.mode=='nist':
        result=verify(args.directory);freeze(args.directory/'nist.json',result)
    else:
        result=compare(args.cpu,args.gpu);freeze(args.output,result)
    print({k:v for k,v in result.items() if k!='sessions'})
