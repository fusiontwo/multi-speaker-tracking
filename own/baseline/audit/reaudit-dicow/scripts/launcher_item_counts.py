"""Re-audit: DiCoW item counts the way the release's dataset forms them (src/data/local_datasets.py:107-118, 153-160, 492-501).

Loads each cut set with lhotse (the official environment's), counts speakers per cut from cut.supervisions (as
get_number_of_speakers_from_monocut), builds to_index_mapping = cumsum, and maps item 0, item N-1 and the 8-process last batch
to (cut id, sorted speaker) with the release's own index arithmetic (np.searchsorted side='right', modulo). Read-only.

    CUDA_VISIBLE_DEVICES= <env>/bin/python -B launcher_item_counts.py OUT.json
"""
import hashlib
import json
import sys
from pathlib import Path

import lhotse
import numpy as np

base = Path('/home/yereum/proj/multi-speaker/own/baseline')
root = (base/'.artifacts').resolve()
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
man = root/'data/manifests'
sets = {
    'ami-sdm-oracle': man/'ami/ami-sdm_cutset_test.jsonl.gz',
    'ami-ihm-oracle': man/'ami/ami-ihm-mix_cutset_test.jsonl.gz',
    'lsmix-1-oracle': man/'librispeechmix/librispeechmix_cutset_test-clean-1mix.jsonl.gz',
    'lsmix-2-oracle': man/'librispeechmix/librispeechmix_cutset_test-clean-2mix.jsonl.gz',
}
for inst in 'ab':
    for split in ('lsmix-1', 'lsmix-2', 'ami-sdm', 'ami-ihm'):
        rec = base/'evidence/inputs'/f"dicow-official-diarizen-driver{'-b' if inst == 'b' else ''}-dicow-{split}-diar-direct-ctc-native.json"
        if rec.is_file():
            d = json.loads(rec.read_bytes())
            if d.get('passed') and d.get('diar_manifest'):
                sets[f'{split}-diar-{inst}'] = Path(d['diar_manifest'])


def spks(cut):
    return sorted({s.speaker for s in cut.supervisions})


result = {}
for name, path in sets.items():
    cs = lhotse.load_manifest(path).to_eager()
    cuts = list(cs)
    counts = np.array([len({s.speaker for s in c.supervisions}) for c in cuts])
    mapping = np.cumsum(counts)
    n = int(mapping[-1])

    def item(idx):
        ci = int(np.searchsorted(mapping, idx, side='right'))
        c = cuts[ci]
        sp = spks(c)
        return f'{c.id}:{sp[(idx - mapping[ci]) % len(sp)]}'
    zero_cuts = [c.id for c, k in zip(cuts, counts) if k == 0]
    result[name] = dict(path=str(path), sha256=sha(path), cuts=len(cuts), items=n, parity='odd' if n % 2 else 'even',
                        cuts_without_speakers=zero_cuts[:20], n_cuts_without_speakers=len(zero_cuts),
                        first_cut=cuts[0].id, first_cut_speakers=spks(cuts[0]), last_cut=cuts[-1].id,
                        last_cut_speakers=spks(cuts[-1]), item_0=item(0), item_last=item(n - 1),
                        eight_process_last_batch=[item(n - 1), item(0)] if n % 2 else None,
                        counts_head=counts[:5].tolist(), counts_tail=counts[-5:].tolist(), cut_types=sorted({type(c).__name__ for c in cuts}))
    print(name, result[name]['cuts'], 'cuts', n, 'items', result[name]['parity'], 'last batch', result[name]['eight_process_last_batch'],
          'zero-speaker cuts', len(zero_cuts), flush=True)
Path(sys.argv[1]).write_text(json.dumps(result, indent=1)+'\n')
