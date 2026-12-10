"""Matched inputs for the supplemental rotation suite; original scene/QA IDs are retained."""
import copy
import hashlib
import json
from pathlib import Path
import re

import pllm_common as C

PAIR = ('rotation_reference', 'rotation_plus90')
FOLDER = Path('gemma/rotation-t4-v1')
INPUT_HASH = 'd00335adc1109fa6097fd7c411d925d9c5413947c7eead64e49181608ef79d98'
SPEC_HASHES = {'test': '2eb26c4892c23bfbb2c39834b79147f218831e6d7e410765bfd05997b6eae812', 'rsl': 'bd1a0fe755206452f9bf790fc7a2914499edd0905305c05d358869fb41caa3d2'}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def checked_plan(root, split):
    # Frozen after independent validation of the exact roster and both input arms.
    path = root/FOLDER/'inputs.json'
    content = path.read_bytes()
    if digest(content) != INPUT_HASH or digest((root/f'data/specs-{split}.jsonl').read_bytes()) != SPEC_HASHES[split]:
        raise ValueError('supplemental rotation manifest or source roster changed')
    return json.loads(content)


def query_pair(scene, q):
    """Rotate the actual numeric slot of the original question, including empty locations."""
    if q['category'] != 'Specific location':
        return None
    for template in C.PROMPTS['T4']['user']['Specific location']:
        pattern = re.escape(template).replace(r'\{azimuth\}', r'(?P<az>[0-9]+)').replace(
            r'\{distance\}', r'(?P<dist>[0-9.]+)')
        match = re.fullmatch(pattern, q['user'])
        if match:
            break
    else:
        raise ValueError(f'unrecognized specific-location question in {scene["id"]}')
    az, distance = int(match['az']), match['dist']
    if az not in C.AZ_VALUES or not any(distance == f'{int(dm)/10:.1f}' for dm in C.DIST_DM):
        raise ValueError('query outside the registered grid')
    target = q['target_source']
    answer = C.answer_t4(None if target is None else scene['sources'][target])
    if answer != q['answer']:
        raise ValueError('target transcript mismatch')
    for angle in (0, 90):
        bearing = (az+angle) % 360
        present = [(i, s) for i,s in enumerate(scene['sources']) if not s['dropped']]
        if target is None:
            if any(C.circ_diff((s['az']+angle)%360, bearing) < 90 for _,s in present):
                return None
        else:
            matches = [i for i,s in present if C.snap_az((s['az']+angle)%360) == bearing
                       and f"{int(C.snap_dist_dm(s['dist']))/10:.1f}" == distance]
            if matches != [target]:
                return None
    return dict(q, user=template.format(azimuth=(az+90)%360, distance=distance))


def cases(root, split, cond, scenes):
    plan = checked_plan(root, split)
    items = []
    scored = {}
    expected = {(r['id'], r['qa']):r for r in plan['rows'][split]}
    if len(expected) != len(plan['rows'][split]):
        raise ValueError('duplicate supplemental QA key')
    for sid, sc in scenes.items():
        if not any((sid, qi) in expected for qi in range(len(sc['qa']))):
            continue
        scored[sid] = sc
        source_scene = copy.deepcopy(sc)
        if cond == PAIR[1]:
            sc['mics_rel'] = [[-y,x,z] for x,y,z in sc['mics_rel']]
            for s in sc['sources']:
                s['az'] = (s['az']+90)%360
                if 'pos' in s:
                    cx,cy,_ = sc['array_center']
                    x,y,z = s['pos']
                    s['pos'] = [cx-(y-cy),cy+(x-cx),z]
        for qi, q in enumerate(sc['qa']):
            entry = expected.get((sid, qi))
            if entry is None:
                sc['qa'][qi] = None  # reserve original QA offsets for the two scorers
                continue
            if q['task'] != entry['task'] or q['task'] not in ('T3','T4'):
                raise ValueError('supplemental task mismatch')
            if cond == PAIR[1]:
                if q['task'] == 'T4':
                    q = query_pair(source_scene, q)
                    if q is None:
                        raise ValueError('ineligible rotation query')
                else:
                    q = dict(q, answer=C.answer_t3([s for s in sc['sources'] if not s['dropped']]))
                sc['qa'][qi] = q
            items.append((sid, qi, q))
    if len(items) != len(expected) or not items:
        raise ValueError(f'incomplete supplemental rotation roster for {split}')
    return scored, items


class Inputs:
    """Verified spatial slices for both CPU arms or the matched RSL archive rows."""
    def __init__(self, root, split, cond, store):
        import numpy as np
        plan = checked_plan(root, split)
        self.entries = {(r['id'],r['qa']):r for r in plan['rows'][split]}
        self.arm = 'plus90' if cond == PAIR[1] else 'reference'
        self.store = copy.copy(store)
        if split == 'test':
            self.store.E = np.load(root/FOLDER/f'test-{self.arm}.npy', mmap_mode='r')
            self.store.index = plan['test_index']
        elif split == 'rsl' and self.arm == 'plus90':
            self.store.E = np.load(root/'controls/emb-rsl-rot90.npy', mmap_mode='r')
            self.store.index = json.loads((root/'controls/index-rsl-rot90.json').read_text())
        elif split != 'rsl':
            raise ValueError(split)

    def spatial(self, sid, qi, mono):
        row = self.entries[sid, qi]
        idx = self.store.index[sid]
        start, k = idx['offset'], idx['K']
        block = self.store.E[start:start+k+1]
        if (k != row['K'] or digest(block.tobytes()) != row[self.arm+'_sha256']
                or digest(mono.tobytes()) != row['mono_sha256']):
            raise ValueError(f'rotation input digest mismatch at {sid}/{qi}')
        return self.store.spatial(sid)
