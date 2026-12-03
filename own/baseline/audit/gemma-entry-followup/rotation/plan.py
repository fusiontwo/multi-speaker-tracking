"""Content matching and eligibility; run and save selection before the frozen encoder."""
from collections import Counter, defaultdict
from functools import lru_cache
import json
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import C, DATA, HERE, ROOT, hash_obj, rosters, rot, run, write


@lru_cache(None)
def speech_hash(name):
    return run.sha(C.LIBRI/name)


def acoustic(sc):
    # Exactly the scene fields read by pllm_render.render, including dry file contents.
    return hash_obj(dict(room=[sc[k] for k in ('room','e_abs','max_order','array_center','mics_rel','n_samples')],
                         sources=[(s['pos'],s['start'],s['n'],s['dropped'],speech_hash(s['utt'])) for s in sc['sources']]))


def match():
    scenes = rosters('test')
    idx = json.loads((DATA/'index-test.json').read_text())
    emb = np.load(DATA/'emb-test.npy', mmap_mode='r')
    rotated = json.loads((ROOT/'controls/index-test-rot90.json').read_text())
    hashes = {}
    for sid,sc in scenes.items():
        off, k = idx[sid]['offset'], idx[sid]['K']
        hashes[sid] = (acoustic(sc), rot.digest(emb[off:off+k+1].tobytes()),hash_obj(sc['mics_rel']),
                       hash_obj([sc['n_samples'],[(s['start'],s['n'],s['dropped']) for s in sc['sources']]]))
    t4 = [sid for sid,sc in scenes.items() if sc['qa'][0]['task']=='T4']
    summary = {}
    for name, pool in [('full_T1',[s for s in scenes if scenes[s]['qa'][0]['task']=='T1']),
                       ('full_T3',[s for s in scenes if scenes[s]['qa'][0]['task']=='T3']),
                       ('indexed_rotations', list(rotated))]:
        counts = {}
        for label, col in [('render_recipe_content',0),('original_embedding_bytes',1),('ordered_array',2),('timing_drops',3)]:
            available = {hashes[s][col] for s in pool}
            counts[label] = sum(hashes[s][col] in available for s in t4)
        summary[name] = dict(candidate_scenes=len(pool),matched_T4=counts)
    if summary['indexed_rotations']['matched_T4']['render_recipe_content']:
        raise ValueError('candidate synthetic alias requires independent channel-content verification before reuse')
    return summary


def main():
    result = dict(protocol_sha256=run.sha(HERE.parent/'ROTATION_PROTOCOL.md'), synthetic_content_match=match(),
                  selected={}, coverage={}, rosters={}, assets={})
    for split in ('test','rsl'):
        scenes = rosters(split)
        rotated = run.read_scenes(DATA/f'specs-{split}sub-rot90.jsonl')
        index = json.loads((ROOT/f'controls/index-{split}-rot90.json').read_text())
        assert rotated.keys()==index.keys()
        chosen = []
        counts = Counter()
        rows = []
        for sid, sc in scenes.items():
            for qi,q in enumerate(sc['qa']):
                task = q['task']
                reason = 'existing control or outside supplemental tasks'
                if task == 'T4':
                    group = 'none' if q['target_source'] is None else 'speaker'
                    if q['category'] != 'Specific location':
                        reason = 'no explicit azimuth and distance'
                    elif rot.query_pair(sc,q) is None:
                        reason = 'ambiguous or inconsistent query'
                    elif split=='rsl' and sid not in index:
                        reason = 'no indexed rotation'
                    elif split=='test' and counts[group]>=4:
                        reason = 'outside CPU sample'
                    else:
                        reason = 'selected'
                        counts[group]+=1
                elif split=='rsl' and task=='T3':
                    reason = 'selected' if sid in index else 'no indexed rotation'
                if reason=='selected':
                    chosen.append(dict(id=sid,qa=qi,task=task))
                rows.append([sid,qi,task,reason])
        result['rosters'][split]=rows
        result['selected'][split]=chosen
        result['coverage'][split]=dict(T4_target_counts=counts,full_tasks=Counter(x[2] for x in rows),
                                       selected_tasks=Counter(x['task'] for x in chosen))
        for p in [DATA/f'specs-{split}.jsonl', DATA/f'specs-{split}sub-rot90.jsonl', DATA/f'emb-{split}.npy',
                  DATA/f'index-{split}.json', ROOT/f'controls/index-{split}-rot90.json',ROOT/f'controls/emb-{split}-rot90.npy']:
            result['assets'][str(p.relative_to(ROOT))]=run.sha(p)
    path=HERE/'selection.json'
    write(path,result)
    print(json.dumps(dict(selection_sha256=run.sha(path),match=result['synthetic_content_match'],counts=result['coverage'],
                          cpu_ids=result['selected']['test']),indent=1))


if __name__=='__main__':
    main()
