"""Trace the official loader's target speaker order and compare it with the earlier split runs."""
import hashlib
import json
from pathlib import Path
import sys

from dicow_runs import aligned_path, base, batch_layout, conditions, cuts, reference_path, root
from native_speaker_batches import native_batches, speaker_pairs

source=root/'src/ts-asr/src'
sys.path[:0]=[str(source),str(source.parent)]
from data.local_datasets import LhotseLongFormDataset, load_cutsets
from torch.utils.data import BatchSampler, SequentialSampler


def trace(path):
    manifest,=load_cutsets([str(path)],False)
    dataset=LhotseLongFormDataset(manifest)
    # The release __getitem__ still selects its cut and speaker. Skip only feature extraction.
    dataset.cut_to_sample=lambda cut,speaker:(cut.id,speaker)
    return [tuple(dataset[i] for i in batch) for batch in BatchSampler(SequentialSampler(dataset),2,False)]


def main():
    records=[]
    for _,suffix,n,_,_,stem in conditions:
        reference=reference_path(stem)
        for mask in (False,True):
            path=aligned_path(suffix) if mask else reference
            rows=cuts(path)
            expected=speaker_pairs(rows)
            groups=native_batches(rows,1 if n<=160 else 32)
            reconstructed=[pair for start,end in groups for pair in speaker_pairs(rows[start:end])]
            assert reconstructed==expected and len(rows)==n
            rec=dict(dataset=suffix,inputs='DiariZen' if mask else 'oracle',recordings=n,
                     source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),groups=groups,
                     speaker_batches=len(expected),sha256=hashlib.sha256(json.dumps(expected).encode()).hexdigest())
            if suffix in ('ami-ihm','lsmix-1') or (mask and suffix=='libri3-clean'):
                assert trace(path)==expected
                rec['release_getitem_verified']=True
            name='dicow-'+suffix+('-diar' if mask else '-oracle')+'-ctc'
            legacy=root/'outputs'/name
            if (legacy/'score.json').is_file():
                rec['previous_full_run']=batch_layout(legacy,path,mask)
            if suffix=='lsmix-1' and not mask:
                old=sorted(rows,key=lambda r:r['id'])
                rec['first_manifest_ids']=[r['id'] for r in rows[:2]]
                rec['first_sorted_ids']=[r['id'] for r in old[:2]]
                rec['previous_sorted_pairs_changed']=sum(a!=b for a,b in zip(expected,speaker_pairs(old),strict=True))
            records.append(rec)
    dest=base/'evidence/inputs/dicow-native-batch-order.json'
    temp=dest.with_suffix('.pending')
    temp.write_text(json.dumps(dict(source=str(source),python=sys.executable,conditions=records),indent=2)+'\n')
    temp.replace(dest)
    print([(r['dataset'],r['inputs'],r.get('previous_full_run'),r.get('previous_sorted_pairs_changed'))
           for r in records if 'previous_full_run' in r or 'previous_sorted_pairs_changed' in r])


if __name__=='__main__':
    main()
