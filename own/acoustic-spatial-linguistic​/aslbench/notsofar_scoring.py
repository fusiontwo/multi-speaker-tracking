"""Official NOTSOFAR text normalization and 5-s tcORC-WER for shared mono ASR."""
import argparse
import dataclasses
import json
from pathlib import Path
import meeteval
from .common import dump, load_manifest, safe_id, progress


def run(args):
    from utils.text_norm_whisper_like import get_txt_norm
    norm=get_txt_norm('chime8');root=Path(args.run);out=root/'notsofar_official_asr'
    dump(out/'protocol.json',dict(normalizer='Official NOTSOFAR utils.text_norm_whisper_like chime8',
        metric='Official MeetEval time_constrained_orc_wer',collar_seconds=5,
        reference_sort='segment',reference_pseudo_word_level_timing='character_based',
        hypothesis_pseudo_word_level_timing='character_based_points',
        hypothesis='Shared raw-mono Whisper output, one stream before speaker attribution',
        relation='All three diarization systems reuse this transcript; per-system tcpWER is stored with their attribution results',
        scope='Scores this declared acoustic-only baseline on release devices; not a reproduction of the full NOTSOFAR CSS+ASR challenge system'))
    completed=0;expected=0
    for split in ['dev','test']:
        rows=load_manifest('notsofar',split);expected+=len(rows)
        for row in rows:
            path=out/split/(safe_id(row['id'])+'.json')
            if path.exists():completed+=1;continue
            hyp=json.loads((root/f'notsofar_{split}'/safe_id(row['id'])/'hypotheses.json').read_text())['asr']
            reference=meeteval.io.SegLST([dict(session_id=row['id'],speaker=s['speaker'],start_time=s['start'],end_time=s['end'],words=norm(s['text'])) for s in row['segments']])
            hypothesis=meeteval.io.SegLST([dict(session_id=row['id'],speaker='mono_stream',start_time=w['start'],end_time=w['end'],words=norm(w['word'])) for w in hyp['words'] if norm(w['word'])])
            if not len(hypothesis):hypothesis=meeteval.io.SegLST([dict(session_id=row['id'],speaker='mono_stream',start_time=0.,end_time=0.,words='')])
            score=meeteval.wer.time_constrained_orc_wer(reference,hypothesis,collar=5)
            dump(path,dict(session=row['id'],meeting=row['metadata']['meeting_id'],split=split,
                device_channels=len(row['channel_ids']),tc_orc_wer=dataclasses.asdict(score)))
            completed+=1
        progress('NOTSOFAR_official_ASR',split=split,completed=len(rows))
    if completed!=expected:raise RuntimeError('Incomplete NOTSOFAR shared-ASR score grid')
    dump(out/'completion.json',dict(status='completed',expected=expected,completed=completed))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);run(p.parse_args())
