"""Independent word and activity scoring on every distinct clean LibriReplay playback source."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from jiwer import process_words
from evaluation.io import read_jsonl,digest
from evaluation.intervals import duration,intersect,merge
from experiments.figures import plt,save


def main():
    root=Path('results/metrics/patse_original_asr')
    summary=json.loads((root/'summary.json').read_text())
    rows=[]
    for p in read_jsonl(root/'clean_sources.jsonl'):
        reference=merge(p['reference_activity'])
        estimated=merge([[s['start'],s['end']] for s in p['segments']])
        if any(a<0 or b>p['audio_seconds']+.001 for a,b in reference):
            raise ValueError('Reference timestamp outside clean source')
        hit=duration(intersect(reference,estimated))
        counts=process_words(' '.join(p['reference']),' '.join(p['hypothesis']))
        errors=counts.substitutions+counts.deletions+counts.insertions
        if errors!=p['word_errors'] or not len(p['reference'])==p['reference_words']:
            raise ValueError('Independent WER calculation differs')
        rows.append(dict(session=p['session'],speaker=p['speaker'],path=p['path'],words=p['reference_words'],
                         errors=errors,substitutions=counts.substitutions,insertions=counts.insertions,deletions=counts.deletions,
                         reference_s=duration(reference),detected_s=duration(estimated),hit_s=hit,vad_s=p['vad_seconds'],
                         asr_s=p['asr_seconds'],audio_s=p['audio_seconds']))
    t=pd.DataFrame(rows)
    if len(t)!=285 or t.session.nunique()!=114 or t.errors.sum()!=summary['errors']:
        raise ValueError('Playback cohort changed')
    by=t.groupby('session')[['errors','words','hit_s','reference_s','detected_s']].sum()
    sums=by.to_numpy()[np.random.default_rng(2026).integers(0,len(by),(2000,len(by)))].sum(axis=1)
    result=dict(WER=summary['WER'],WER_ci95=np.quantile(sums[:,0]/sums[:,1],[.025,.975]).tolist(),
        SAD_recall=t.hit_s.sum()/t.reference_s.sum(),SAD_precision=t.hit_s.sum()/t.detected_s.sum(),
        substitutions=int(t.substitutions.sum()),insertions=int(t.insertions.sum()),deletions=int(t.deletions.sum()),
        seconds=float(t.audio_s.sum()),inference_RTF=float((t.vad_s+t.asr_s).sum()/t.audio_s.sum()),
        protocol_sha256=summary['protocol_sha256'],analysis_sha256=digest(__file__),
        scope='285 original pre-playback clean targets, grouped by 114 dialogue sessions. Original Silero and Whisper family. The demo has predictions but no published paired transcript here; no trained PATSE extraction score.')
    (root/'activity_and_WER.json').write_text(json.dumps(result,indent=2)+'\n')
    t.to_csv('results/tables/patse_clean_asr_sources.csv',index=False)
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
