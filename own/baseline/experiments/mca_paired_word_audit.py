"""Compare frozen pre/post MCA word receipts on the identical physical input and references."""
import json
from pathlib import Path

import meeteval

from evaluation.io import digest, read_jsonl
from experiments.notsofar_native_whisper import CHALLENGE
import sys
sys.path.insert(0,str(CHALLENGE))
from scripts.serial_experiments import save
from utils.scoring import get_txt_norm

Q=Path('results/metrics/baseline_qualification')
OLD=Q/'mca_four/MTG_32000'
NEW=Q/'mca_spatial_repair/MTG_32000'


def read(path):return json.loads(path.read_text())


def chronological_wer(reference, hypothesis):
    # A word-time transcription is available for each real reference turn.
    # Source order is the final tie-breaker, independent of any post-hoc matching.
    norm=get_txt_norm('chime8')
    def stream(rows):
        timed=sorted(rows,key=lambda item:(item[1],item[2],str(item[3])))
        return norm(' '.join(str(item[0]) for item in timed))
    result=meeteval.wer.siso_word_error_rate(stream(reference),stream(hypothesis))
    return dict(errors=result.errors,words=result.length,WER=result.error_rate)


def main():
    old,new=(read(p/'word_scores.json') for p in [OLD,NEW])
    protocols=[read(d/'protocol.json') for d in (OLD,NEW)]
    for key in ('session','recording','inputs','seed'):
        if protocols[0][key]!=protocols[1][key]:raise ValueError(f'Mismatched {key}')
    sid=protocols[0]['session'];device=protocols[0]['recording']
    session=next(s for s in read_jsonl('results/manifests/sessions.jsonl') if s['dataset']=='notsofar' and s['session']==sid)
    annotation=Path(session['utterances'][0]['annotation_source'])
    ref=[(w,a,b,row['speaker_id']) for row in read(annotation) for w,a,b in row['word_timing']]
    raw=Path('results/metrics/notsofar_native_whisper/test')/sid/device/'ctm.jsonl'
    scores=dict(raw=chronological_wer(ref,[(r['word'],r['start'],r['end'],'') for r in read_jsonl(raw)]))
    for name,p in [('failed',OLD),('repaired',NEW)]:
        words=read_jsonl(p/'words.jsonl')
        scores[name]=chronological_wer(ref,[(r['word'],r['start'],r['end'],r['speaker']) for r in words])
    if old['organizer']!=new['organizer'] or new['raw_transcript']!=digest(raw):
        raise ValueError('Scoring inputs or normalization differ')
    save(NEW/'paired_words.json', dict(chronological_WER=scores,failed=old['scores'],repaired=new['scores'],
        evidence={str(p):digest(p) for p in (OLD/'word_scores.json',NEW/'word_scores.json',annotation,raw)},
        scope='Same 363.38 s previously examined test meeting, physical microphone, known reference word times and native Large-v3. Chronological WER pools speakers in word-onset order and depends on timing in overlap. Organizer tcpWER uses turn texts and speaker identities. Raw diarization assignment can change between weights.'))


if __name__=='__main__':main()
