"""Matched speaker diversity on the existing immutable Gemma training code and parent optimizer."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
T2=HERE.parent
ROOT=HERE.parents[4]
sys.path.insert(0,str(T2))

def read(p):return json.loads(p.read_bytes())
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def schedule():
    result=[]
    for i in range(8):
        part=[]
        for j in range(4):
            k=(4*i+j)%16
            modes=('native','rotated') if (k + i//4)%2==0 else ('rotated','native')
            part.append((k,modes))
        result.append(part)
    assert set(Counter(k for b in result for k,_ in b).values())=={2}
    assert all(len({k for k,_ in b})==4 for b in result)
    return result

def roster():
    import prepare as old
    C=old.C
    g3=read(T2.parent/'g3-roster.json')
    oldids={sid for stage in g3['stages'] for sid,_ in stage['examples']}
    oldids.update(sid for rows in g3['heldout'].values() for sid,_ in rows)
    matched=read(T2/'roster.json')
    specs={}
    for split in ('train','val'):
        specs[split]=sorted(map(json.loads,(C.OUT/'data'/f'specs-{split}.jsonl').read_bytes().splitlines()),key=lambda s:s['id'])
    reserved_spk=set()
    reserved_utt=set()
    def reserve(scene):
        for v in scene['sources']:
            reserved_spk.add(v['spk'])
            reserved_utt.add(v['utt'])
    for scenes in specs.values():
        for scene in scenes:
            if scene['id'] in oldids:reserve(scene)
    for group in matched['splits'].values():
        for row in group:reserve(row['scene'])
    groups={'val':matched['splits']['val']}
    for name,split,n in [('train','train',16),('fresh','val',4)]:
        selected=[]
        for scene in specs[split]:
            if not scene['id'].startswith(split+'-t2-') or scene['id'] in oldids:continue
            audible=[s for s in scene['sources'] if not s['dropped']]
            if len(audible)!=1:continue
            source=audible[0]
            if source['spk'] in reserved_spk or source['utt'] in reserved_utt:continue
            selected.append(dict(scene=scene,utterance_sha256=sha(C.LIBRI/source['utt'])))
            reserve(scene)
            if len(selected)==n:break
        assert len(selected)==n,(name,len(selected))
        groups[name]=selected
    return dict(splits=groups,system=matched['system'],question=matched['question'],parent=matched['parent'],
                protocol=sha(HERE/'registration.md'),schedule=schedule(),driver=sha(Path(__file__)),
                parent_roster_sha256=sha(T2/'roster.json'),renderer=sha(T2/'prepare.py'),optimizer=sha(T2/'learn.py'))

def main(action):
    import prepare as old
    output=old.OUT.parent/'t2-diversity-20261204'
    output.mkdir(exist_ok=True)
    old.HERE=HERE
    # GEM must continue to refer to the original real-weights and encoder receipts.
    original_out=old.OUT
    old.OUT=output
    old.prepare_roster=roster
    r=roster()
    old.store(HERE/'roster.json',r)
    if action=='roster':return
    if action=='render':
        # The exact four matched pairs are already present. Bind their original NPZ to the new trial
        # while keeping the original release-encoder measurements and both registrations.
        for item in r['splits']['val']:
            sid=item['scene']['id']
            source=read(original_out/(sid+'.json'))
            path=original_out/(sid+'.npz')
            assert source['bundle']==sha(path) and source['registration']==read(T2/'roster.json')['protocol']
            dest=output/path.name
            if not dest.exists():os.link(path,dest)
            assert path.samefile(dest)
            old.store(output/(sid+'.json'),dict(source,registration=r['protocol'],parent_registration=source['registration']))
        old.main()
        report=read(HERE/'upstream.json')
        major=report['majorities']
        old.store(HERE/'admission.json',dict(majorities=major,admitted=major['train']>=12 and major['val']>=3 and major['fresh']>=3,
                                            upstream_sha256=sha(HERE/'upstream.json')))
        return
    gate=read(HERE/'admission.json')
    assert gate['upstream_sha256']==sha(HERE/'upstream.json')
    if not gate['admitted']:
        print('Physical encoder precondition not met',gate['majorities'])
        return
    # Import only in the torch environment. Keep existing update, subject-level loss, parameter,
    # RNG, atomic checkpoint and inference implementations byte-identical to the matched run.
    import learn
    learn.OUT=output
    learn.HERE=HERE
    learn.pair_schedule=schedule
    store_inner=old.store
    def save(path,value):
        if path==HERE/'result.json':
            e=value['endpoint']
            assert all(v['zero_correct']==0 for v in e.values())
            assert len(value['updates'])==8 and sum(len(v['presentations']) for v in value['updates'])==64
            value=dict(value,task_learning=e['train']['correct']>=12 and e['val']['correct']>=3 and e['fresh']['correct']>=3
                       and e['train']['correct']>value['initial_train'],official_G3=False,official_sft_metrics=0)
        store_inner(path,value)
    learn.store=save
    learn.main()

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=('roster','render','train'))
    main(parser.parse_args().action)
