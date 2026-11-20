"""Fixed post-hoc prompt-format diagnostic, preserving the primary C3 run.

Interface noncompliance must not be conflated with an inability to recognize
speech. These exploratory prompts are not selected on held-out test scores.
"""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import numpy as np
import soundfile as sf
from . import audio_language_experiment as alm
from .common import SR,dump,normalize,progress,sha


PROMPTS={
    'official_plain':'What does the person say?',
    'single_text_json':'Transcribe the speech in English. Return JSON with a single key "text" containing only the spoken words. Do not describe speakers or sounds.'}


def lexical(reference,text):
    r=normalize(' '.join(s['text'] for s in reference)).split();h=normalize(text).split()
    hits=sum((Counter(r)&Counter(h)).values())
    return dict(reference_words=len(r),hypothesis_words=len(h),lexically_supported_words=hits,
        lexical_word_recall=hits/len(r) if r else None,lexical_extra_words=len(h)-hits,lexical_missed_words=len(r)-hits,
        note='Word-multiset support only; no word order, speaker attribution, or independent listening verification')


def run(args):
    root=Path(args.run).resolve();prior=Path(args.prior).resolve();out=root/'audio_format_diagnostic';out.mkdir(parents=True,exist_ok=True)
    cases=[]
    extension=bool(getattr(args,'audio_cases',None))
    folders=[('notsofar',Path(args.audio_cases).resolve())] if extension else [('notsofar',prior/'audio_language'),('wolf',root/'wolf_audio')]
    for dataset,folder in folders:
        for p in sorted(folder.glob('*_0/T1_raw_mono.json')):
            r=json.loads(p.read_text());cases.append(dict(id=dataset+'_'+p.parent.name,dataset=dataset,
                audio=str(p.parent/'raw.wav'),reference=r['case']['ref'],baseline=str(p),
                reference_status='Released reference' if dataset=='notsofar' else 'Unverified headset ASR'))
    for p in ([] if extension else sorted((prior/'clean_counterfactual').glob('*/raw_mixture.json'))):
        c=json.loads((p.parent/'case.json').read_text());cases.append(dict(id='clean_'+p.parent.name,dataset='clean_synthetic',
            audio=str(p.parent/'mixture.wav'),reference=c['reference'],baseline=str(p),reference_status='Full clean source-file transcripts'))
    expected_cases=getattr(args,'expected_cases',41)
    if len(cases)!=expected_cases:raise RuntimeError(f'Expected {expected_cases} fixed cases, got {len(cases)}')
    if extension:
        frozen=json.loads((root/'audio_format_extension_protocol.json').read_text())
        if sorted(c['id'] for c in cases)!=frozen['case_ids'] or frozen['prompts']!=PROMPTS:raise ValueError('Diagnostic differs from frozen selection or development prompts')
    for c in cases:c['audio_sha256']=sha(c['audio'])
    dump(out/'protocol.json',dict(cases=cases,prompts=PROMPTS,expected=len(cases)*len(PROMPTS),
        selection='First fixed window of each of 129 test meetings; frozen case list; no selection by response quality' if extension else 'First fixed window of every existing NOTSOFAR/WOLF selected recording and all fifteen existing clean counterfactual mixtures; no selection by response quality',
        timing='Prompts inherited unchanged from the completed development diagnostic; selection frozen before the current test ALM responses; primary C3 scores unchanged' if extension else 'Exploratory diagnostic added after primary output schema failures were observed; primary C3 scores remain unchanged',
        model='Same pinned Qwen2-Audio checkpoint, quantization and generation settings as primary C3',
        official_prompt_source='https://huggingface.co/Qwen/Qwen2-Audio-7B-Instruct',
        scope='Output-format sensitivity and lexical content support, not a replacement diarization score or untouched test benchmark',
        parse='For single_text_json require a string text value. Otherwise retain the original raw response as scored text, including malformed output.'))
    model=alm.AudioModel();rows=[]
    for case in cases:
        audio,rate=sf.read(case['audio'],dtype='float32')
        if rate!=SR or audio.ndim!=1:raise ValueError('Expected stored mono input with original sample rate')
        baseline=json.loads(Path(case['baseline']).read_text())
        responses=baseline.get('responses',[baseline.get('response')])
        baseline_text=' '.join(t['text'] for r in responses for t in alm.canonical_turns(r))
        base_metrics=lexical(case['reference'],baseline_text)
        rows.append(dict(case=case['id'],dataset=case['dataset'],condition='primary_strict_turn_schema',
            **base_metrics,reference_status=case['reference_status']))
        for name,prompt in PROMPTS.items():
            path=out/case['id']/(name+'.json')
            if path.exists():result=json.loads(path.read_text())
            else:
                alm.INSTRUCTION=prompt;response=model.generate(audio)
                parsed=response.get('parsed');valid=isinstance(parsed,dict) and isinstance(parsed.get('text'),str)
                transcript=parsed['text'] if name=='single_text_json' and valid else response['raw']
                result=dict(case=case,prompt=prompt,condition=name,response=response,
                    expected_text_schema_valid=valid if name=='single_text_json' else None,
                    metrics=lexical(case['reference'],transcript),reference_status=case['reference_status'])
                dump(path,result)
            rows.append(dict(case=case['id'],dataset=case['dataset'],condition=name,**result['metrics'],reference_status=case['reference_status']))
            progress('ALM_format_diagnostic',case=case['id'],condition=name)
    with (out/'lexical_metrics.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    summary=[]
    for dataset in sorted({r['dataset'] for r in rows}):
        for condition in ['primary_strict_turn_schema',*PROMPTS]:
            subset=[r for r in rows if r['dataset']==dataset and r['condition']==condition]
            summary.append(dict(dataset=dataset,condition=condition,n=len(subset),
                mean_lexical_word_recall=float(np.mean([r['lexical_word_recall'] for r in subset])),
                lexical_extra_words=sum(r['lexical_extra_words'] for r in subset),
                reference_status=subset[0]['reference_status']))
    dump(out/'summary.json',summary)
    done=sum((out/c['id']/(name+'.json')).exists() for c in cases for name in PROMPTS)
    if done!=len(cases)*len(PROMPTS):raise RuntimeError('Incomplete diagnostic')
    dump(out/'completion.json',dict(status='completed',expected=len(cases)*len(PROMPTS),completed=done,primary_results_overwritten=False,frozen_selection_sha256=sha(root/'audio_format_extension_protocol.json') if extension else None))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--prior',required=True);p.add_argument('--audio-cases');p.add_argument('--expected-cases',type=int,default=41);run(p.parse_args())
