"""Independent audibility review inputs and saved-output schema correction.

This does not fill human judgments or rerun models. Prior raw responses and
scoring artifacts are immutable; the schema correction has its own table.
"""
import argparse
import csv
import json
from pathlib import Path
from .common import dump
from .audio_language_experiment import canonical_turns,valid_turn_schema


def writecsv(path,rows):
    if not rows:return
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def run(args):
    prior=Path(args.prior).resolve();root=Path(args.run).resolve();out=root/'review';out.mkdir(parents=True,exist_ok=True)
    rows=[];schemas=[]
    for folder in [prior/'audio_language',prior/'clean_counterfactual',root/'wolf_audio']:
        for path in sorted(folder.glob('*/*.json')):
            r=json.loads(path.read_text())
            if 'condition' not in r or 'metrics' not in r:continue
            responses=r.get('responses',[r['response']] if 'response' in r else [])
            if not responses:raise RuntimeError('No saved model response')
            valid=[valid_turn_schema(s) for s in responses]
            schemas.append(dict(experiment=folder.name,case=path.parent.name,condition=r['condition'],
                original_valid_schema=r['metrics'].get('valid_output_schema'),corrected_valid_schema=all(valid),
                valid_responses=sum(valid),responses=len(valid),raw_artifact=str(path),
                correction='Require an explicit turns list; preserve aliases; missing/metadata-only JSON is not a valid transcription schema; WER/cpWER unchanged'))
            if folder.name!='clean_counterfactual':continue
            case=json.loads((path.parent/'case.json').read_text());condition=r['condition']
            if condition.startswith('text_'):continue
            speech=' '.join(t['text'] for s in responses for t in canonical_turns(s))
            rows.append(dict(case=case['id'],condition=condition,mixture_audio=str(path.parent/'mixture.wav'),
                isolated_source_0=str(path.parent/'isolated_0.wav'),isolated_source_1=str(path.parent/'isolated_1.wav'),
                original_source_0=case['source_files'][0],original_source_1=case['source_files'][1],
                reference_0=case['reference'][0]['text'],reference_1=case['reference'][1]['text'],
                response=speech,hint=r.get('hint'),schema_valid=all(valid),
                grounded_correct_words='',ungrounded_words='',missed_words='',wrong_speaker_words='',
                audio_supported_evidence='',reviewer='',review_completed=''))
    writecsv(out/'audio_schema_correction.csv',schemas)
    destination=out/'audibility_review.csv'
    if not destination.exists():writecsv(destination,rows)
    dump(out/'instructions.json',dict(audibility_items=len(rows),schema_items=len(schemas),
        review_policy='Listen to the actual input and isolated source controls; record evidence and reviewer identity. Empty cells are unreviewed. Model-generated judgments are not independent listening annotations.',
        categories=['Grounded Correct','Ungrounded Insertion','Missed','Wrong-speaker Attribution'],
        schema_correction='Earlier scorer treated a missing turns key as an empty list and could mark it valid. This separate audit corrects that flag without rewriting the original responses or WER.',
        completion=False))
    dump(out/'completion.json',dict(status='prepared',human_audibility_review_complete=False,items=len(rows),schema_audited=len(schemas)))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--prior',required=True);run(p.parse_args())
