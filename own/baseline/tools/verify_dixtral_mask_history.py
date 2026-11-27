"""Run the official speaker masks at weight upload and paper submission against identical eval cuts."""
import argparse
import ast
from collections import Counter
import hashlib
import importlib.metadata
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from lhotse import CutSet
from lhotse.cut import Cut
from transformers import AutoProcessor

from dixtral_asr_runs import base, datasets, root, sha

repo=root/'src/dixtral'
sys.path.insert(0,str(repo/'src'))
from data.local_datasets import LhotseLongFormDataset


def read(path):
    return json.loads(path.read_bytes())


def mask_method(code):
    tree=ast.parse(code)
    cls,=[c for c in tree.body if isinstance(c,ast.ClassDef) and any(getattr(f,'name',None)=='get_stno_mask' for f in c.body)]
    return {name:next(f for f in cls.body if getattr(f,'name',None)==name)
            for name in ('get_stno_mask','_create_stno_masks')}


def method_hash(node):
    return hashlib.sha256(ast.dump(node,include_attributes=False).encode()).hexdigest()


def origin_files(acquire):
    import requests
    folder=root/'docs/dixtral-mask-source-history'
    folder.mkdir(exist_ok=True)
    def load(name,url):
        file=folder/(name+'.json')
        if acquire and not file.is_file():
            response=requests.get(url,timeout=30)
            response.raise_for_status()
            response.json()
            tmp=file.with_suffix('.pending')
            tmp.write_bytes(response.content)
            tmp.replace(file)
        return read(file),dict(url=url,sha256=sha(file),file=str(file.relative_to(root)))
    api='https://huggingface.co/api/models/BUT-FIT/Dixtral_QA'
    registered=read(base/'locks/hub.json')['dixtral']['revision']
    commits,one=load('hf-commits',api+'/commits/'+registered)
    first=next(row for row in commits if row['title']=='Upload DixtralForConditionalGeneration')
    tree,two=load('weight-tree',api+'/tree/'+first['id'])
    history,three=load('github-at-weights','https://api.github.com/repos/BUTSpeechFIT/Dixtral/commits?until='+first['date']+'&per_page=1')
    return commits,tree,history,[one,two,three]


def sources():
    protocol=read(base/'evidence/inputs/dixtral-asr-protocol.json')
    paper=next(row for row in read(base/'evidence/paper-versions.json') if row['model']=='dixtral')
    history,tree,git_history,records=origin_files(False)
    assert records==read(base/'evidence/inputs/dixtral-mask-history-origins.json')
    upload=next(c for c in history if c['title']=='Upload DixtralForConditionalGeneration')
    digests={w['path']:w['lfs']['oid'] for w in tree if w['path'].endswith('.safetensors')}
    assert protocol['weights']==digests and history[0]['id']==protocol['checkpoint_revision']
    git_at_upload=git_history[0]['sha']
    assert git_at_upload==subprocess.check_output(['git','-C',str(repo),'rev-list','--first-parent','-1',
        '--before='+upload['date'],protocol['dixtral_commit']],text=True).strip()
    path='src/data/local_datasets.py'
    revisions=dict(weight_upload=git_at_upload, before_change='f41eddc6f73fa341e45a807da0821a4fd975db16',
                   after_change='2ccd4972960962a588836ac60eb30d02aa638a7c',
                   paper_submission=paper['public_default_branch_at_paper_submission'], current=protocol['dixtral_commit'])
    source,methods={},{}
    for key,rev in revisions.items():
        code=subprocess.check_output(['git','-C',str(repo),'show',rev+':'+path])
        methods[key]=mask_method(code)
        source[key]=dict(commit=rev,loader_sha256=hashlib.sha256(code).hexdigest(),
                         functions={n:method_hash(v) for n,v in methods[key].items()})
        if key=='current':
            assert (repo/path).read_bytes()==code
    assert all(row['functions']['_create_stno_masks']==source['current']['functions']['_create_stno_masks'] for row in source.values())
    assert source['weight_upload']['functions']==source['before_change']['functions']
    assert source['after_change']['functions']==source['paper_submission']['functions']==source['current']['functions']
    assert source['weight_upload']['functions']!=source['current']['functions']
    namespace=dict(np=np,CutSet=CutSet,Cut=Cut)
    # Exact function from the locked author tree, evaluated with the current identical class helper.
    exec(compile(ast.Module(body=[methods['weight_upload']['get_stno_mask']],type_ignores=[]),str(repo/path),'exec'),namespace)
    return protocol,namespace['get_stno_mask'],dict(source=source,weight_upload=upload['id'],
        weight_uploaded_at=upload['date'],model_revision=history[0]['id'],weight_sha256=digests,
        paper_submission=paper['compared_paper_submission'],lhotse=importlib.metadata.version('lhotse'))


def compare(key, pilot):
    protocol,previous,origin=sources()
    spec=protocol['table_3'][datasets[key]]
    manifest=root/'data/manifests'/spec['manifest']
    assert sha(manifest)==spec['cutset_sha256']
    all_cuts=CutSet.from_file(manifest).to_eager()
    proc=AutoProcessor.from_pretrained(root/'models/dixtral',local_files_only=True)
    native=LhotseLongFormDataset(cutset=all_cuts,feature_extractor=proc.feature_extractor)
    cuts=list(all_cuts)[:2] if pilot else all_cuts
    totals=Counter()
    audit=hashlib.sha256()
    examples=[]
    qa_rows={}
    qa_checked=Counter()
    if key=='nsf':
        qa_file=base/'evidence/inputs/dixtral-speaker-masks.json'
        qa_rows={(v['cut'],v['speaker']):v for v in read(qa_file)['rows']}
    for cut in cuts:
        totals['cuts']+=1
        # Only the last frame of genuine audio can be partly padding.
        real=(cut.num_samples+319)//320
        whole=cut.num_samples//320
        for speaker in native.get_cut_spks(cut):
            old=previous(native,cut,speaker)
            new=native.get_stno_mask(cut,speaker)
            assert old.dtype==new.dtype==np.float32 and old.shape==new.shape
            assert np.allclose(old.sum(1),1,atol=2e-6) and np.all(new.sum(1)==1)
            changed=np.any(old!=new,axis=1)
            diff=np.flatnonzero(changed)
            qa=qa_rows.get((cut.id,speaker))
            if qa:
                classes=np.argmax(new,axis=1).astype(np.uint8)
                assert hashlib.sha256(classes.tobytes()).hexdigest()==qa['official_mask_sha256']
                qa_checked.update(summary_inputs=1,frames=len(new),changed_frames=len(diff))
            totals.update(inputs=1,affected_inputs=int(len(diff)>0),frames=len(new),real_frames=real,
                changed_frames=len(diff),changed_complete_real_frames=int(changed[:whole].sum()),
                changed_padding_only_frames=int(changed[real:].sum()),
                current_incomplete_target_real_frames=int(np.count_nonzero(new[:real,1]!=1)) if key=='lsmix-1' else 0)
            hashes=[hashlib.sha256(x.tobytes()).hexdigest() for x in (old,new)]
            audit.update(json.dumps([cut.id,speaker,len(new),len(diff),*hashes],separators=(',',':')).encode()+b'\n')
            if len(examples)<4:
                examples.append(dict(cut=cut.id,speaker=speaker,samples=cut.num_samples,
                    old_new_mask_sha256=hashes,changed_frames=len(diff),
                    first_frame_differences=[dict(frame=int(i),old=old[i].tolist(),new=new[i].tolist()) for i in diff[:3]]))
    if not pilot:
        assert totals['cuts']==spec['cuts'] and totals['inputs']==spec['target_speaker_inputs']
    result=dict(dataset=datasets[key],manifest_sha256=sha(manifest),**origin,counts=dict(totals),
                ordered_comparisons_sha256=audit.hexdigest(),examples=examples,
                scope='Both historical source methods execute with the same installed Lhotse and roster. The table authors did not identify their scoring-time commit.')
    if qa_rows:
        if not pilot:
            assert qa_checked['summary_inputs']==len(qa_rows)==758
        result['verified_qa_summary_inputs']=dict(source_sha256=sha(qa_file),**qa_checked)
    file=base/'evidence/inputs'/f'dixtral-{key}-mask-history-{"pilot" if pilot else "full"}.json'
    if file.exists():
        assert result==read(file)
    else:
        pending=file.with_suffix('.pending'); pending.write_text(json.dumps(result,indent=2)+'\n');pending.replace(file)
    print(key,dict(totals),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset',choices=['lsmix-1','ami-sdm','nsf','lsmix-2','lsmix-3'])
    parser.add_argument('--pilot',action='store_true')
    parser.add_argument('--acquire',action='store_true',help='Fetch missing pinned official model and repository history records.')
    args=parser.parse_args()
    if args.acquire:
        _,_,_,records=origin_files(True)
        target=base/'evidence/inputs/dixtral-mask-history-origins.json'
        if target.is_file():
            assert records==read(target)
        else:
            target.write_text(json.dumps(records,indent=2)+'\n')
    compare(args.dataset,args.pilot)
