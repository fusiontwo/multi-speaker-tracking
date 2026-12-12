import ast
import gzip
import hashlib
import json
from pathlib import Path
import re
import numpy as np
from transformers import WhisperTokenizerFast

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]
ART=(ROOT/'.artifacts').resolve()
release=ART/'src/ts-asr-pristine-4f100c039dd1-b'
cache=ART/'outputs/dicow-nsf-b-token-recovery/tokens'


def load(p):
    return json.loads(p.read_bytes())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    a,b=[load(HERE/(side+'.json')) for side in ('a','b')]
    key=lambda v:(v['session'],v['speaker'])
    missing=set(map(key,a['missing_tracks']))|set(map(key,b['missing_tracks']))
    stats={key(r):r for r in b['rows']}
    controls={}
    for row in b['rows']:
        if row['session'] in {sid for sid,_ in missing} and row['emitted_segments']>0:
            controls.setdefault(row['session'],key(row))
    target=missing|set(controls.values())
    score=load(HERE.parent/'recovery/verified/nsf-diar-b.json')
    cmd=score['command']
    mask,=[s.split('=[',1)[1][:-1] for s in cmd if s.startswith('data.eval_diar_cutsets=')]
    with gzip.open(mask,'rt') as f:
        cuts=list(map(json.loads,f))
    order=[(c,sp) for c in cuts for sp in sorted({v['speaker'] for v in c['supervisions']})]
    assert len(order)==777
    file=release/'src/utils/evaluation.py'
    # Execute the pinned source function, without importing the ASR training stack.
    func,=[node for node in ast.parse(file.read_bytes()).body if isinstance(node,ast.FunctionDef) and node.name=='parse_string_to_objects']
    ns={'re':re}
    exec(compile(ast.Module([func],[]),str(file),'exec'),ns)
    parse=ns['parse_string_to_objects']
    assert parse('<|0.00|> <|1.00|>')==[] and parse('<|0.00|>hello<|1.00|>')[0]['text']=='hello'
    tok=WhisperTokenizerFast.from_pretrained(str(ART/'models/dicow'),predict_timestamps=True,local_files_only=True)
    words=load(HERE/'word-coverage.json')
    completed=load(ART/'outputs/dicow-nsf-b-token-recovery/completed.json')
    ref=Path(completed['inputs']['manifest'])
    assert sha(ref)==completed['inputs']['manifest_sha256']
    word_ids={(r['session'],r['empty_track']) for r in words['results']}
    binding=dict(same_ref=words['source']==sha(ref),same_masks=words['masks']==sha(Path(mask)),
                 same_tracks=word_ids==set(map(key,b['missing_tracks'])),word_report_sha256=sha(HERE/'word-coverage.json'))
    if all(binding[k] for k in ('same_ref','same_masks','same_tracks')):
        binding['independent_word_coverage']=words['independent']
    detail=[]
    ownership=hashlib.sha256()
    seen=set()
    for idx,(cut,sp) in enumerate(order):
        k=(cut['recording']['id'],sp)
        path=cache/f'{idx//2:05d}.npz'
        if idx%2==0:
            receipt=load(path.with_suffix('.json'))
            assert receipt['request']['index']==idx//2 and sha(path)==receipt['sha256']
            with np.load(path,allow_pickle=False) as raw:
                labels,tokens_by_row=raw['labels'],raw['tokens']
            assert len(labels)==len(tokens_by_row)==min(2,len(order)-idx)
        label=labels[idx%2].copy()
        label[label==-100]=tok.pad_token_id
        decoded_label=tok.decode(label,skip_special_tokens=True)
        assert decoded_label==cut['id']+','+sp and k not in seen
        seen.add(k)
        ownership.update(json.dumps([idx,decoded_label,*k],ensure_ascii=False).encode()+b'\n')
        if k not in target: continue
        tokens=tokens_by_row[idx%2].copy()
        tokens[tokens==-100]=tok.pad_token_id
        decoded=tok.decode(tokens,decode_with_timestamps=True,skip_special_tokens=True)
        objects=parse(decoded)
        valid=[v for v in objects if v['end']<=cut['duration']+5]
        assert len(valid)==stats[k]['emitted_segments'],(k,len(valid),stats[k])
        detail.append(dict(session=k[0],speaker=sp,batch=idx//2,row=idx%2,sha256=sha(path),
                           is_missing=k in missing,raw_text_sha256=hashlib.sha256(decoded.encode()).hexdigest(),
                           nonempty_lexical_text=bool(re.sub(r'<\|[\d.]+\|>',' ',decoded).strip()),
                           timestamps=len(re.findall(r'<\|[\d.]+\|>',decoded)),parsed=len(objects),
                           out_of_bounds=len(objects)-len(valid),emitted=len(valid),
                           reference_overlap_seconds=stats[k]['reference_overlap_seconds']))
    assert len(detail)==len(target) and seen==stats.keys() and len(seen)==777
    dest=HERE/'raw-tracks.json'
    tmp=dest.with_suffix('.pending')
    tmp.write_text(json.dumps(dict(source_sha256=sha(file),mask_sha256=sha(Path(mask)),control_speakers=len(controls),
        raw_label_owners=len(seen),unique_recordings=len({sid for sid,_ in seen}),ordered_ownership_sha256=ownership.hexdigest(),
        word_audit_binding=binding,same_AB_missing=set(map(key,a['missing_tracks']))==set(map(key,b['missing_tracks'])),rows=detail),indent=1)+'\n')
    tmp.replace(dest)

if __name__=='__main__':
    main()
