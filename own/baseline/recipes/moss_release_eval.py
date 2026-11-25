"""Decode/scoring entry point for the SGLang and OpenMOSS benchmark distribution."""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys

from moss import ReleaseDecoder

parser=argparse.ArgumentParser()
parser.add_argument('dataset',choices=['movies','aishell','google','alimeeting'])
parser.add_argument('output',type=Path)
parser.add_argument('--start',type=int,default=0)
parser.add_argument('--count',type=int)
parser.add_argument('--score',action='store_true')
parser.add_argument('--channel-mean',action='store_true',help='score original 8-channel AISHELL-4 mean waveforms from moss_aishell.sh')
parser.add_argument('--pilot-score',action='store_true',help='only validate the scorer on the first completed recording')
parser.add_argument('--device',default='auto')
args=parser.parse_args()
base=Path(__file__).resolve().parents[1]
root=(base/'.artifacts').resolve()
if args.dataset=='alimeeting':
    folder=root/'data/alimeeting/far_mean'
    metadata=folder.parent/'moss-far-mean.jsonl'
else:
    folder=root/'data'/('moss-'+args.dataset)/'validation'
    metadata=folder/'metadata.jsonl'
rows=[json.loads(s) for s in metadata.read_text().splitlines()]
expected={'movies':800,'aishell':20,'google':25,'alimeeting':20}[args.dataset]
assert len(rows)==len({r['file_name'] for r in rows})==expected
if args.dataset!='alimeeting':
    lock=json.loads((base/'locks'/('moss-'+args.dataset+'.json')).read_text())
    files={m['rfilename']:m for m in lock['files']}
args.output.mkdir(exist_ok=True,parents=True)
def target(row):
    return args.output/(Path(row['file_name']).stem+'.json')
if args.channel_mean and not (args.dataset=='aishell' and args.score):
    parser.error('--channel-mean requires aishell --score')
if args.pilot_score and not args.score:
    parser.error('--pilot-score requires --score')
if args.score:
    sys.path.insert(0,str(root/'src/sglang-eval'))
    from benchmarks.metrics.transcribe_diarize_metrics import DiarizationRow,compute_diarization_metrics
    scored=[]
    if args.channel_mean:
        pairs=json.loads((base/'evidence/inputs/moss-benchmarks.json').read_text())['aishell']['pairs']
        names={r['published']:Path(r['raw']).stem for r in pairs}
        assert set(names)=={Path(r['file_name']).name for r in rows} and len(set(names.values()))==20
        sha_lines=(args.output/'preprocessing.sha256').read_text().splitlines()
        sha={Path(line.split(maxsplit=1)[1]).name:line.split()[0] for line in sha_lines}
    for row in rows:
        pred=target(row)
        audio=folder/row['file_name']
        if args.channel_mean:
            stem=names[Path(row['file_name']).name]
            pred=args.output/(stem+'.json')
            audio=args.output/(stem+'.wav')
            if args.pilot_score and not pred.exists():continue
            if audio.exists():
                with audio.open('rb') as fp:actual=hashlib.file_digest(fp,'sha256').hexdigest()
            else:
                actual=json.loads(audio.with_suffix('.wav.sha256.json').read_text())['original_sha256']
            assert actual==sha[audio.name]
        res=json.loads(pred.read_text())
        scored.append(DiarizationRow(row['file_name'],str(audio),row['transcription'],res['raw_text']))
        if args.pilot_score:break
    assert len(scored)==(1 if args.pilot_score else expected)
    m=compute_diarization_metrics(scored)
    dest=args.output/('score-pilot.json' if args.pilot_score else 'score.json')
    dest.write_text(json.dumps(asdict(m),indent=2)+'\n')
    print(m.metrics_percent)
else:
    decoder=ReleaseDecoder(args.device)
    for row in rows[args.start:(args.start+args.count if args.count else None)]:
        p=folder/row['file_name']
        sha=hashlib.sha256(p.read_bytes()).hexdigest()
        expected_sha=row['sha256'] if args.dataset=='alimeeting' else files['validation/'+row['file_name']]['lfs']['sha256']
        assert sha==expected_sha
        dest=target(row)
        if dest.exists():raise FileExistsError(dest)
        result=decoder.transcribe(p,5120 if args.dataset=='movies' else 65536)
        result.update(input_sha256=sha,file_name=row['file_name'])
        with dest.open('x') as f:json.dump(result,f,ensure_ascii=False)
        print(p.name,flush=True)
