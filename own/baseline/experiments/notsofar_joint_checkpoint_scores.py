"""Join native recognition after joint training to the two existing same-turn lexical results."""
import argparse
import json
from pathlib import Path
import tempfile

import pandas as pd

from evaluation.io import digest,read_jsonl,write_jsonl
from experiments.notsofar_native_actions import fixed_words
from experiments.notsofar_original_word_scorer import calc_wer
from experiments.notsofar_separated_words import tokens
from experiments.notsofar_word_attribution import timed_reference
from scripts.serial_experiments import save

M=Path('results/metrics')


def read(p):
    return json.loads(p.read_text())


def main():
    p=argparse.ArgumentParser();p.add_argument('split');p.add_argument('device');a=p.parse_args()
    sid,dev=a.device.split('/');tag=sid+'_'+dev
    original=M/'notsofar_adapted_separation'/a.split/a.device
    new=M/'notsofar_joint_checkpoint'/a.split/a.device
    s=next(s for s in read_jsonl('results/manifests/sessions.jsonl') if s['dataset']=='notsofar' and s['split']==a.split and s['session']==sid)
    mapping=read(M/'notsofar_challenge_sc_nsd'/a.split/a.device/'metrics.json')['SC_initialized_NSD']['mapping']
    hyp=[dict(session_id=tag,speaker=w['speaker'],words=w['word'],start_time=w['start'],end_time=w['end']) for w in read_jsonl(new/'words.jsonl')]
    scores,extra=fixed_words(timed_reference(s),tokens(sid,hyp),mapping,5)
    write_jsonl(new/'unmatched_words.jsonl',extra)
    reference=pd.DataFrame(read(Path(s['utterances'][0]['annotation_source'])));reference['meeting_id']=sid
    with tempfile.TemporaryDirectory() as t:
        f=Path(t)/'words.json';f.write_text(json.dumps(hyp or [dict(session_id=tag,speaker='empty',words='',start_time=0.,end_time=0.)]))
        r=calc_wer(str(Path(t)/'score'),str(f),str(f),reference,tn='chime8',collar=5,save_visualizations=False).iloc[0]
    table=pd.read_csv(original/'turn_word_transitions.csv')
    if table.utterance_id.duplicated().any():raise ValueError('Ambiguous reference turn')
    rr=[scores[u] for u in table.utterance_id]
    if any(sum(q.values())!=n for q,n in zip(rr,table.reference_tokens,strict=True)):raise ValueError('Reference token mismatch')
    table['joint_correct']=[q['correct'] for q in rr]
    joint=table.reference_tokens.gt(0)&table.joint_correct.eq(table.reference_tokens)
    table['joint_all_words']=joint
    raw=table.raw_all_words;early=table.enhanced_all_words
    old=read(original/'scores.json')
    if r.tcp_length!=old['reference_words']:raise ValueError('Organizer reference mismatch')
    table.to_csv(new/'turns.csv.gz',index=False)
    save(new/'scores.json',dict(words=int(r.tcp_length),raw_errors=old['raw_errors'],early_errors=old['enhanced_errors'],
        joint_errors=int(r.tcp_errors),joint_deletions=int(r.tcp_deletions),joint_insertions=int(r.tcp_insertions),
        joint_substitutions=int(r.tcp_substitutions),tcORC_errors=int(r.tcorc_errors),turns=len(table),raw_fully_correct=int(raw.sum()),
        raw_to_joint_gains=int((~raw & joint).sum()),raw_to_joint_damage=int((raw & ~joint).sum()),
        raw_to_early_gains=int((~raw & early).sum()),raw_to_early_damage=int((raw & ~early).sum()),
        unique_early=int((~raw & early & ~joint).sum()),unique_joint=int((~raw & ~early & joint).sum()),
        shared_gains=int((~raw & joint & early).sum()),oracle_gains=int((~raw & (joint|early)).sum()),
        initially_missed=int(table.initially_missed.sum()),initial_miss_joint_words=int((table.initially_missed & ~raw & joint).sum()),
        fixed_identity_insertions=len(extra),source_turns_sha256=digest(original/'turn_word_transitions.csv'),
        definition='A fully covered turn has all normalized reference words aligned on the correct fixed identity. Insertions are stored separately. The per-turn union uses reference words for selection.'))


if __name__=='__main__':
    main()
