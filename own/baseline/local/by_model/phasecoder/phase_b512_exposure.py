"""Compute draw-weighted coverage and identity shortcuts from the entire actual B512 stream."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np


def collect(folders, end):
    meta = {}
    paths = {}
    for root in folders:
        for path in root.glob("block-*.json"):
            for slot, utterance, offset, digest in json.loads(path.read_text())["ingredients"]:
                value = utterance, offset, digest
                if slot in meta and meta[slot] != value:
                    raise ValueError(f"Inconsistent slot {slot}")
                meta[slot] = value
        for path in root.glob("draws-*.npz"):
            step = int(path.stem.split("-")[-1])
            if step <= end:
                if step in paths:
                    raise ValueError(f"Duplicate endpoint {step}")
                paths[step] = path
    count = Counter()
    active = Counter()
    labels = {}
    prev = 0
    for step, path in sorted(paths.items()):
        with np.load(path) as data:
            draw = data["slot_and_azimuth"]
        assert draw.shape == (step-prev, 512, 2)
        prev = step
        ix, counts = np.unique(draw[...,0], return_counts=True)
        count.update(dict(zip(ix.tolist(), counts.tolist())))
        kept = draw[draw[...,1] != 37]
        keys, freq = np.unique(kept[:,0]*38 + kept[:,1], return_counts=True)
        for code, n in zip(keys, freq):
            slot, y = divmod(int(code), 38)
            if labels.setdefault(slot,y) != y:
                raise ValueError(f"Slot {slot} has multiple direction targets")
            active[slot] += int(n)
    assert prev == end and sum(count.values()) == end*512
    tables = {k:defaultdict(Counter) for k in ("speaker", "utterance", "room", "channels")}
    rir_to_utterance = defaultdict(set)
    angle = Counter()
    for slot, n in active.items():
        utt, _, rir = meta[slot]
        room = (slot % 1500000)//2
        y = labels[slot]
        angle[y] += n
        rir_to_utterance[rir].add(utt)
        for key, value in zip(tables, (utt.split("-")[0], utt, room, 3+room%6)):
            tables[key][value][y] += n
    def summarize(table):
        return dict(identities=len(table),
                    weighted_in_sample_modal_accuracy=sum(max(c.values()) for c in table.values())/sum(active.values()),
                    median_distinct_directions=float(np.median([len(c) for c in table.values()])))
    freq = np.array(sorted(count.values(), reverse=True))
    return dict(updates=end, samples=int(freq.sum()), unique_slots=len(freq),
                active=int(sum(active.values())), presented_rirs=len({meta[i][2] for i in count}),
                active_rirs=len(rir_to_utterance), rooms=len({(i%1500000)//2 for i in count}),
                top_one_percent_slots_draw_share=float(freq[:int(np.ceil(.01*len(freq)))].sum()/freq.sum()),
                max_draws_per_slot=int(freq[0]), median_draws_per_slot=float(np.median(freq)),
                slots_over_full_recipe_mean=int((freq>86).sum()),
                active_rirs_with_one_utterance=sum(len(v)==1 for v in rir_to_utterance.values()),
                global_modal_accuracy=max(angle.values())/sum(angle.values()),
                identity_upper_bound={k:summarize(v) for k,v in tables.items()})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folders",nargs="+",type=Path)
    p.add_argument("--until",required=True,type=int)
    p.add_argument("--output",required=True,type=Path)
    a=p.parse_args()
    a.output.write_text(json.dumps(collect(a.folders,a.until),indent=2)+"\n")
