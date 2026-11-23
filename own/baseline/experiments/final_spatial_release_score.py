"""Read release transcripts and source IDs in their native order after selecting from audio."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path

from rapidfuzz.distance import Levenshtein
from evaluation.io import read_jsonl, digest


def native_transcripts(folder):
    info=list(csv.DictReader((folder/'meeting_info.txt').open(),delimiter='\t'))
    transcript={}
    for i,(line,row) in enumerate(zip((folder/'utterance_transcription.txt').read_text().splitlines(),info,strict=True)):
        name,words=line.split('\t',1)
        assert name==f'utterance_{i}.wav'
        transcript[name]=(words.replace('<NOISE>','').replace('<SPOKEN_NOISE>','').split(),row['utterance_id'])
    return transcript


def score(root):
    path=Path('results/metrics/libricss_original_asr_test')
    inputs=read_jsonl(path/'inputs.jsonl')
    raw={r['utterance_id']:r['hypothesis'] for r in read_jsonl(path/'predictions.jsonl')}
    batches=sorted((root/'spatialnet').glob('*.json'))
    rows={r['uid']:r for b in batches for r in json.loads(b.read_text())['rows']}
    previous=set(json.loads(Path('results/metrics/baseline_qualification/spatialnet/protocol.json').read_text())['input_ids'])
    dev_dirs={Path(x['path']).parents[2]/'transcription' for x in read_jsonl(path.parent/'libricss_original_asr_dev/inputs.jsonl')}
    dev={source for directory in dev_dirs for _,source in native_transcripts(directory).values()}
    assert len(rows)==len(inputs)==4479 and len(batches)==40
    folders={};scores=defaultdict(Counter)
    for x in inputs:
        audio=Path(x['path'])
        directory=audio.parents[2]/'transcription'
        if directory not in folders:
            folders[directory]=native_transcripts(directory)
        uid=x['utterance_id'];r=rows[uid]
        chosen=max(range(2),key=lambda i:r['energy'][i])
        assert chosen==r['slot'] and r['source_sha256']==x['audio_sha256']
        ref,source=folders[directory][audio.name]
        assert ref==x['reference']
        both=[Levenshtein.distance(ref,h) for h in r['hypotheses']]
        edits=dict(utterances=1,words=len(ref),raw=Levenshtein.distance(ref,raw[uid]),energy=both[chosen],oracle=min(both))
        scores['release_all'].update(edits)
        if source not in dev:
            scores['source_disjoint'].update(edits)
            if uid not in previous:
                scores['source_disjoint_outside_216'].update(edits)
    return dict(recordings=len(folders),dev_recordings=len(dev_dirs),totals=scores,
                annotations={str(d/'utterance_transcription.txt'):digest(d/'utterance_transcription.txt') for d in folders})


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('directory',type=Path)
    root=p.parse_args().directory
    (root/'spatial_release_score.json').write_text(json.dumps(score(root),indent=2)+'\n')
