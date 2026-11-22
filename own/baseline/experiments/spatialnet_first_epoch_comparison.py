"""Pair the measured first epoch with the original raw microphone and 2,100-update checkpoint."""
import csv
import json
from pathlib import Path

from evaluation.io import digest, read_jsonl
from scripts.serial_experiments import save

METRICS=Path('results/metrics')
PRE=METRICS/'spatialnet_intermediate_dev/2100'
EPOCH=METRICS/'spatialnet_full_source_recovery'
RAW=METRICS/'libricss_original_asr_dev'
OUT=METRICS/'baseline_qualification/spatialnet/first_epoch'


def read(path):
    return json.loads(path.read_text())


def select_grid(path, params):
    matches=[row for row in read_jsonl(path) if all(row[k]==v for k,v in params.items())]
    if len(matches)!=1:
        raise ValueError('Exactly one row must use the protocol’s fixed LM setting')
    return matches[0]['utterances']


def index(rows):
    by_id={r['utterance_id']:r for r in rows}
    if len(rows)!=544 or len(by_id)!=len(rows):
        raise ValueError('Incomplete original development cohort')
    return by_id


def main():
    old=read(PRE/'summary.json')
    protocol=read(PRE/'protocol.json')
    validation=read(EPOCH/'validation_001.json')
    reported=read(EPOCH/'epoch_001.json')
    if (digest(PRE/'protocol.json')!=old['protocol_sha256'] or digest(RAW/'scores.jsonl')!=protocol['raw_scores_sha256']
            or validation['checkpoint_sha256']!=digest(EPOCH/'epoch_001.pt') or reported['updates']!=10000
            or reported['checkpoint_sha256']!=validation['checkpoint_sha256']):
        raise ValueError('Weights or conditioning have changed')
    setting=protocol['grid']
    pre=[]
    for f,sha in old['groups'].items():
        if digest(PRE/f)!=sha:
            raise ValueError(f)
        pre.extend(read(PRE/f)['utterances'])
    raw,earlier,later=map(index,[select_grid(RAW/'scores.jsonl',setting),pre,select_grid(EPOCH/'validation_001/scores.jsonl',setting)])
    observed={r['utterance_id']:r['source_sha256'] for r in read_jsonl(EPOCH/'validation_001/separation.jsonl')}
    if raw.keys()!=earlier.keys() or earlier.keys()!=later.keys() or observed!=protocol['inputs']:
        raise ValueError('Utterance IDs or waveform content differ')
    rows=[]
    for ident,r in raw.items():
        before,after=earlier[ident],later[ident]
        if not (r['reference']==before['reference']==after['reference']):
            raise ValueError('Comparison requires identical transcripts')
        rows.append(dict(utterance=ident,words=r['reference_words'],raw=r['word_errors'],
                         step2100=before['word_errors'],epoch1=after['word_errors']))
    words=sum(r['words'] for r in rows)
    scores={}
    for name in ('raw','step2100','epoch1'):
        errors=sum(r[name] for r in rows)
        scores[name]=dict(word_errors=errors,WER=errors/words,exact_utterances=sum(r[name]==0 for r in rows))
    if (words!=old['reference_words'] or scores['step2100']['word_errors']!=old['word_errors']
            or scores['raw']['WER']!=old['raw_WER']):
        raise ValueError('Published earlier score cannot be reproduced')
    OUT.mkdir(parents=True,exist_ok=True)
    table=OUT/'paired_utterances.csv'
    with table.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    save(OUT/'summary.json',dict(utterances=len(rows),words=words,selection=setting,scores=scores,
        prior_exact_recovered=sum(r['step2100']>0 and r['epoch1']==0 for r in rows),
        prior_exact_damaged=sum(r['step2100']==0 and r['epoch1']>0 for r in rows),
        epoch_callback=validation['corrected_dev_min'],epoch_validation_seconds=validation['runtime_seconds'],
        peak_separator_bytes=validation['separation_peak_torch_allocated_bytes'],
        evidence={str(p):digest(p) for p in (PRE/'summary.json',RAW/'scores.jsonl',EPOCH/'validation_001/scores.jsonl',table)},
        scope='Six recordings from one LibriCSS development parent. Same raw-development grid and original BLSTM/Kaldi. Separated stream selected by reference per utterance. CPU versus CUDA separator execution differs across weight checkpoints.'))


if __name__=='__main__':
    main()
