"""Use the authors' RTTM conversion and check all MagicData-RAMC error times."""
import gzip
import json
from pathlib import Path
import tempfile

import pandas as pd
from evaluation.io import digest
from evaluation.metrics import diarization
from evaluation.records import attach_prediction
from experiments.beyond_der_ami_analysis import nist_score
from experiments.voxconverse_analysis import classify_speakers, summarize

ROOT = Path('results/metrics/beyond_der_ramc')


def rttm_turns(path):
    turns = []
    for index,line in enumerate(path.read_text(encoding='utf-8-sig').splitlines()):
        fields = line.split('\t',4)
        if len(fields) < 4 or len(fields[0]) < 3 or (fields[0][0],fields[0][-1]) not in (('[',']'),('(',')')):
            raise ValueError(f'Unexpected annotation in {path} line {index+1}')
        start,end = map(float,fields[0][1:-1].split(','))
        length = round(end-start,2)
        if not (0 <= start <= end < float('inf')) or not fields[1].strip():
            raise ValueError('Invalid original turn')
        turns.append(dict(start=start,end=start+length,duration=length,
            speaker=fields[1].strip(),utterance_id=f'{path.parent.name}:{index}',
            text=fields[3],annotation_kind='Original timestamped transcript with author RTTM duration rounding'))
    return turns


def main():
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--repack',action='store_true',help='Independently score the pinned test-only HF redistribution')
    args=parser.parse_args()
    prefix='ramc_repack' if args.repack else 'ramc'
    root=Path('results/metrics/beyond_der_ramc_repack') if args.repack else ROOT
    done = json.loads((root/'complete.json').read_text())
    if (done['sessions'],done['records'],done['protocol_sha256']) != (43,129,digest(root/'protocol.json')) or not done['gzip_crc_verified']:
        raise ValueError('Complete verified MagicData source and 129 predictions required')
    rows, speakers = [], []
    with tempfile.TemporaryDirectory() as d:
        work = Path(d)
        for session,receipt in done['receipts'].items():
            base = root/session
            if any(digest(base/k) != v for k,v in receipt.items()):
                raise ValueError('Changed test output or annotation')
            pred = json.loads((base/'predictions.json').read_text())
            truth = rttm_turns(base/'reference.txt')
            duration = pred['frames']/pred['sample_rate']
            uem = [[0.,duration]]
            ref = work/'ref.rttm'
            ref.write_text(''.join(f"SPEAKER {session} 1 {t['start']:.9f} {t['duration']:.2f} <NA> <NA> {t['speaker']} <NA> <NA>\n" for t in truth if t['duration'] > 0))
            upath = work/'scored.uem'
            upath.write_text(f'{session} 1 0 {duration:.9f}\n')
            s = dict(dataset='MagicData-RAMC',session=session,split='test',leakage_group=session,uem=uem,utterances=truth)
            for profile,value in pred['profiles'].items():
                m = diarization(truth,value['segments'],uem)
                native = nist_score(session,value,ref,upath,work)
                diff = max(abs(m[k]-v) for k,v in native.items())
                if diff > .005001:
                    raise ValueError(f'RAMC independent score disagreement {session} {diff}')
                turns = attach_prediction(s,'official_wav',profile,value['segments'],m)
                with gzip.open(base/(profile+'_turns.jsonl.gz'),'wt',encoding='utf-8') as f:
                    for turn in turns:
                        f.write(json.dumps(turn,ensure_ascii=False)+'\n')
                err = value['first_stop']-m['reference_count']
                rows.append(dict(**{k:v for k,v in m.items() if k not in ('mapping','scored_uem')},session=session,
                    profile=profile,count_bias=err,count_hit=err == 0,count_within_one=abs(err)<=1,
                    turns=len(turns),miss_turns=sum(t['utterance_level_miss'] for t in turns),
                    audio_s=duration,first_stop=value['first_stop'],feature_s=pred['frontend_s'],model_s=value['model_s'],
                    nist_max_abs_s=diff))
                for row in classify_speakers(truth,value['segments'],m['mapping'],uem):
                    speakers.append(dict(session=session,profile=profile,reference_count=m['reference_count'],**row))
    table = pd.DataFrame(rows)
    if len(table) != 129 or table.duplicated(['session','profile']).any():
        raise ValueError('RAMC coverage mismatch')
    stats = summarize(table)
    table.to_csv('results/tables/'+prefix+'_session_scores.csv',index=False)
    pd.DataFrame(speakers).to_csv('results/failure_analysis/'+prefix+'_speakers.csv',index=False)
    out = dict(conditions=stats.to_dict('records'),sessions=43,conditions_scored=129,
               max_nist_difference_seconds=float(table.nist_max_abs_s.max()),protocol_sha256=digest(root/'protocol.json'),
               source_archive_sha256=done['archive_sha256'],analysis_sha256=digest(__file__),
               scorer_sha256=digest('vendor/dscore/scorelib/md-eval-22.pl'),
               scope='Three fixed local TA models on all official MagicData-RAMC test conversations. Full waveform UEM, zero collar, all reference overlaps. Author RTTM duration rounding and all marked events retained. Intervals resample recordings. Original training pool and pretraining unavailable.')
    if args.repack:
        if done['archive_sha256']!='f586de2c855682ddf13aa3ff6905aee007496b2e9501af7f9f1987c8e8eb2156':
            raise ValueError('Pinned test redistribution hash differs')
        out['scope']+=' Source transport is the audited HF redistribution. Original archive parity applies only to explicitly matched members.'
        out['independently_matched_publisher_audio']=done['independently_matched_publisher_audio']
        out['table_sha256']=digest('results/tables/'+prefix+'_session_scores.csv')
    (root/'summary.json').write_text(json.dumps(out,indent=2)+'\n')
    print(stats.to_string(index=False))


if __name__ == '__main__':
    main()
