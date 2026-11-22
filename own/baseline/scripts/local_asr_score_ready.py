"""Prepare per-device scores for sealed local transcriptions while the GPU processes later meetings."""
import json
import os
from pathlib import Path
from unittest.mock import patch

from evaluation.io import digest, read_jsonl
from evaluation.records import ground_truth_records
from experiments import notsofar_original_word_scorer as organizer
from experiments.notsofar_word_attribution import score_meeting
from scripts.notsofar_challenge_roster import MANIFEST, OUT as DEVICES


def main():
    root=Path('results/metrics/notsofar_native_whisper/test')
    precursor=Path('results/metrics/notsofar_challenge_sc_nsd/test')
    completed=json.loads((precursor/'completion.json').read_text())['receipts']
    native_protocol=digest(root/'protocol.json')
    sessions={s['session']:s for s in read_jsonl(MANIFEST) if s['dataset']=='notsofar' and s['split']=='test'}
    for idx,path in enumerate(sorted(root.glob('MTG_*/*/complete.json')),1):
        src=path.parent;s= sessions[src.parent.name]; key=s['session']+'/'+src.name
        if key not in completed:raise ValueError('Unknown roster entry')
        speech=json.loads(path.read_text())
        if digest(src/'ctm.jsonl')!=speech['word_sha256'] or speech['protocol_sha256']!=native_protocol:
            raise ValueError('Invalid native transcript')
        chars={r['utterance_id']:r for r in ground_truth_records(s)}
        primary=DEVICES/'predictions'/key
        pre=precursor/key
        if digest(pre/'complete.json')!=completed[key]:raise ValueError('Invalid precursor')
        for directory,words,output,raw in ((primary,src,root,True),(pre,pre/'words',precursor,False)):
            proof=json.loads((directory/'complete.json').read_text())
            if digest(directory/'profiles.json')!=proof['files']['profiles.json']:
                raise ValueError('Invalid device diarization')
            preds=json.loads((directory/'profiles.json').read_text())
            if raw:
                profiles={'single_stream':[], 'reference_activity':s['utterances']}
                profiles.update({k:v['segments'] for k,v in preds.items()})
            else:
                if speech['input_sha256']!=proof['source_sha256']:raise ValueError('Mismatched waveforms')
                profiles=preds;words.mkdir(exist_ok=True)
                for name in ('complete.json','ctm.jsonl'):
                    if not (words/name).exists():os.link(src/name,words/name)
                    if digest(words/name)!=digest(src/name):raise ValueError('Stale hard link')
            score_meeting(words,s,profiles,chars)
            with patch.object(organizer,'OUT',output/'organizer'/src.name):organizer.grade(words,s,profiles)
            native=json.loads((words/'word_scores.json').read_text())
            if set(native['conditions'])!=set(profiles) or native['reference_sha256']!=s['annotation_sha256']:
                raise ValueError('Cached scorer conditions differ')
        print(idx,key,flush=True)


if __name__=='__main__':main()
