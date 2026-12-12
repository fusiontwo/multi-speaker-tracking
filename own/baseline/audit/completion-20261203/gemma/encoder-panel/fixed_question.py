"""Read spatial direction from the actual paired encoder and projected inputs before SFT."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import counterfactual as data
import counterfactual_train as training


def token_check(roster):
    from transformers import AutoTokenizer
    g = training.G
    cfg = json.loads((training.actual.SNAP / 'config.json').read_bytes())
    tok = AutoTokenizer.from_pretrained(training.actual.SNAP, local_files_only=True)
    names = dict(bsa='<unused0>', esa='<unused1>', sot='<start_of_turn>', eot='<end_of_turn>')
    ids = {name:tok.convert_tokens_to_ids(token) for name,token in names.items()}
    ids['bos'] = tok.bos_token_id
    assert tok.unk_token_id not in ids.values()
    expected = ([ids['bsa']] + [g.SPATIAL_PH]*188 + [ids['esa'], cfg['boa_token_id']]
                + [cfg['audio_token_id']]*188 + [cfg['eoa_token_id']])
    pairs = 0
    for group in roster.values():
        for task, rows in group.items():
            for row in rows:
                encoded = [g.encode_example(tok, ids, data.C.PROMPTS[task]['system'], row['question'], a)
                           for a in row['answers']]
                (prompt, a), (other, b) = encoded
                start = prompt.index(ids['bsa'])
                assert prompt == other and prompt[start:start+len(expected)] == expected
                assert a != b and a[-1] == b[-1] == ids['eot']
                pairs += 1
    assert pairs == 96
    schedule = training.schedule(roster, json.loads((HERE.parent/'g3-plan.json').read_bytes())['stages'])
    tr_ids = {r['id'] for group in roster['train'].values() for r in group}
    for item in schedule:
        for a,b in zip(item['batch'][::2], item['batch'][1::2], strict=True):
            assert a['id'] == b['id'] and a['id'] in tr_ids and {a['mode'],b['mode']} == {0,1}
    return dict(pairs=pairs, updates=len(schedule), presentations=sum(len(x['batch']) for x in schedule))


def ridge(x, y, n):
    center = x[:n].mean(axis=0)
    train = x[:n] - center
    gram = train @ train.T
    reg = .01 * np.trace(gram) / n
    assert reg > 0
    prior = y[:n].mean(axis=0)
    coef = np.linalg.solve(gram + reg*np.eye(n), y[:n] - prior)
    output = (x-center) @ train.T @ coef + prior
    return np.rad2deg(np.arctan2(output[:,1], output[:,0])) % 360


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    roster = json.loads((HERE.parent/'counterfactual-roster.json').read_bytes())['groups']
    check = token_check(roster)
    archive = json.loads((HERE.parent/'kv/g3-training.json').read_bytes())
    cp = Path(archive['checkpoint'])
    assert data.digest(cp) == archive['sha256']
    with torch.device('meta'):
        projector = torch.nn.Sequential(torch.nn.Linear(256,2048), torch.nn.GELU(), torch.nn.Linear(2048,2048))
    weights = torch.load(cp, mmap=True, map_location='cpu', weights_only=False)['proj']
    projector.load_state_dict({k.removeprefix('net.'):v for k,v in weights.items()}, assign=True)
    projector.eval().requires_grad_(False)
    binding = json.loads((HERE.parent/'counterfactual-inputs.json').read_bytes())
    receipts = dict(binding['bundles'])
    rows, pre, post, angles = [], [], [], []
    with torch.inference_mode():
        for split in ('train', 'val'):
            selected = {r['id']:r for r in roster[split]['T2']}
            with (data.SOURCE/f'specs-{split}.jsonl').open() as f:
                for line in f:
                    scene = json.loads(line)
                    if scene['id'] not in selected:
                        continue
                    row = selected.pop(scene['id'])
                    sid = row['id']
                    label = scene['qa'][row['qi']]['category'].split()[-1]
                    s, = [s for s in scene['sources'] if not s['dropped']]
                    direction = [s['az'], (s['az']+180)%360]
                    answers = [v == 'yes' for v in row['answers']]
                    assert [data.REGIONS[label](a) for a in direction] == answers and answers[0] != answers[1]
                    receipt = data.OUT/(sid+'.json')
                    assert data.digest(receipt) == receipts[sid]
                    path = receipt.with_suffix('.npz')
                    assert json.loads(receipt.read_bytes())['bundle'] == data.digest(path)
                    starts = np.arange(data.C.N_SPATIAL)*data.C.HOP
                    mask = (starts>=s['start']) & (starts+data.C.WIN<=min(scene['n_samples'],s['start']+s['n']))
                    assert mask.any()
                    with np.load(path,allow_pickle=False) as z:
                        for mode in ('native','rotated'):
                            x = torch.tensor(z[mode][mask].astype('f4'))
                            with torch.autocast('cpu',dtype=torch.bfloat16):
                                projected = projector(x)
                            assert projected.dtype == torch.bfloat16
                            pre.append(x.double().mean(0).numpy())
                            post.append(projected.double().mean(0).numpy())
                    rows.append(dict(id=sid,split=split,region=label,reference=direction,answers=answers,windows=int(mask.sum())))
                    angles.extend(direction)
            assert not selected
    radians = np.deg2rad(angles)
    y = np.stack([np.cos(radians),np.sin(radians)],axis=1)
    counts = {}
    for name, inputs in [('encoder',pre),('projected_bf16',post)]:
        predictions = ridge(np.stack(inputs),y,32)
        sums = dict(train=0,val=0)
        for i,row in enumerate(rows):
            pair = predictions[2*i:2*i+2]
            region = data.REGIONS[row['region']]
            answers = [bool(region(a)) for a in pair]
            assert [answers[0]]*2 != row['answers']
            passed = answers == row['answers']
            row[name] = dict(predicted=pair.tolist(),absolute_errors=[data.C.circ_diff(a,b) for a,b in zip(pair,row['reference'])],
                             passed=passed,duplicate_nominal_passed=False)
            sums[row['split']] += int(passed)
        counts[name] = sums
    data.seal(HERE/'fixed-question.json',dict(counts=counts,controls=dict(physical=20,duplicate_nominal=0),
        tokenizer=check,rows=rows,adapter=archive['sha256'],inputs=data.digest(HERE.parent/'counterfactual-inputs.json'),
        code=data.digest(Path(__file__)),protocol=data.digest(HERE/'fixed-question.md')))
    print(counts,check,flush=True)


if __name__ == '__main__':
    main()
