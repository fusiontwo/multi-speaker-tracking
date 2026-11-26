"""Verify the original inputs, reference PCM and all four no-separation control scores for a full MERL split."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

import soundfile as sf


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


parser=argparse.ArgumentParser()
parser.add_argument('--speakers',required=True,choices=(2,3),type=int)
parser.add_argument('--verify-restored', action='store_true', help='Verify a restored split against the archived clean generation.')
args=parser.parse_args()
s=args.speakers
base=Path(__file__).resolve().parents[1]
root=(base/'.artifacts').resolve()
corpus=root/'data/arraydps'
ds=corpus/f'merl-{s}mix-test'
out=root/f'outputs/arraydps-{s}mix-mixture'
recordings=json.loads((ds/'manifest.json').read_text())
assert len(recordings)==len({r['id'] for r in recordings})==3000
if args.verify_restored:
    sys.path.insert(0,str(base/'recipes'))
    from arraydps_spatial_benchmark import restored_roster
    assert recordings==restored_roster(s)
originals={r['path']:r['sha256'] for r in json.loads((corpus/'merl-originals.json').read_text())}
summary=json.loads((out/'summary.json').read_text())
assert summary['files']==3000 and summary['speakers']==s and summary['mode']=='unprocessed mixture'
published=dict(zip(('SDR_dB','SI_SDR_dB','PESQ','eSTOI'),('0.2','0.0','1.81','0.545') if s==2 else ('-3.0','-3.3','1.50','0.371')))
scores={k:[] for k in published}
valid_sources={k:[] for k in published}
missing={k:[] for k in published}
used=set()
receipts=hashlib.sha256()
scored=hashlib.sha256()
frames=0
for index,row in enumerate(recordings):
    p=ds/f'{index:04d}'
    receipt=p/'manifest.json'
    assert json.loads(receipt.read_text())==row and row['index']==index and row['rir_index']==25001+index
    assert row['speakers']==len(row['original_sha256'])==s
    for name,digest in row['original_sha256'].items():
        assert originals['wsj0/'+name.removeprefix('wsj0/')]==digest
        used.add(name)
    assert set(row['files'])=={'mix',*[f's{i+1}' for i in range(s)]}
    for key,item in row['files'].items():
        audio=p/item['file']
        assert sha(audio)==item['sha256']
        pcm,rate=sf.read(audio,dtype='int16',always_2d=True)
        assert rate==8000 and pcm.shape==(row['files']['mix']['frames'],4 if key=='mix' else 1)
        assert hashlib.sha256(pcm.astype('<i2',copy=False).tobytes()).hexdigest()==item['pcm_sha256']
    score_file=out/f'{index:04d}.json'
    score=json.loads(score_file.read_text())
    assert score['id']==row['id'] and score['index']==index and score['input_manifest_sha256']==sha(receipt)
    trial,=score['trials']
    for key,values in scores.items():
        channels=trial['per_source'][key]
        assert len(channels)==s
        valid_sources[key].extend(v for v in channels if v is not None)
        if None in channels:
            errors=[e for e in trial['metric_errors'] if e['metric']==key]
            assert [e['source'] for e in errors]==[i+1 for i,v in enumerate(channels) if v is None]
            assert trial['metrics'][key] is None
            missing[key].extend(dict(index=index,trial=0,**e) for e in errors)
        else:
            assert math.isclose(math.fsum(channels)/s,trial['metrics'][key],abs_tol=1e-10)
            values.append(trial['metrics'][key])
    frames+=row['files']['mix']['frames']
    receipts.update(sha(receipt).encode())
    scored.update(sha(score_file).encode())
if 'per_recording_index_sha256' in summary:
    assert scored.hexdigest()==summary['per_recording_index_sha256']
observed={k:math.fsum(v)/len(v) if len(v)==len(recordings) else None for k,v in scores.items()}
for k,v in observed.items():
    if v is None:
        assert summary[k]['mean'] is None and missing[k]==summary[k]['missing']
        valid=valid_sources[k]
        assert len(valid)==summary[k]['scored_sources']==s*len(recordings)-len(missing[k])
        assert math.isclose(math.fsum(valid)/len(valid),summary[k]['observed_sources_mean'],abs_tol=1e-10)
    else:
        assert math.isclose(v,summary[k]['mean'],abs_tol=1e-10)
report=dict(speakers=s,mixtures=len(recordings),source_utterances=len(used),sample_frames=frames,
            references=len(recordings)*s,sample_rate=8000,paper_tables=[2,4,5] if s==2 else [7],
            paper_row='Mixture',published=published,observed=observed,
            agrees_at_published_precision={k:None if observed[k] is None else round(observed[k],len(v.split('.')[1]))==float(v) for k,v in published.items()},
            separation_model_executed=False,roster_sha256=sha(ds/'manifest.json'),summary_sha256=sha(out/'summary.json'),
            audio_receipts_sha256=receipts.hexdigest(),score_receipts_sha256=scored.hexdigest(),scorer=summary['scorer'])
if any(missing.values()):
    report['incomplete_metrics']={k:summary[k] for k in missing if missing[k]}
dest=base/'evidence/inputs'/f'arraydps-{s}mix-unprocessed.json'
if args.verify_restored:
    assert report==json.loads(dest.read_bytes())
    report=dict(speakers=s, recordings=len(recordings), verified_audio_files=len(recordings)*(s+1),
                decoded_int16_values=frames*(4+s), sample_frames=frames,
                clean_generation_evidence_sha256=sha(dest), restored_roster_sha256=sha(ds/'manifest.json'),
                original_receipts_sha256=receipts.hexdigest(), source_utterances=len(used),
                scope='Restored MERL audio and references, file and decoded PCM hashes. Separation quality requires inference.')
    dest=dest.with_name(f'arraydps-{s}mix-restored-pcm.json')
dest.write_text(json.dumps(report,indent=2)+'\n')
print(report,flush=True)
