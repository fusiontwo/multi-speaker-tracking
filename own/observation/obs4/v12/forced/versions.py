"""Verify the actual overlap of the two local transcript releases."""
from build import files,load,root,base,Path,sha
small=base/'data/nsf-audio/benchmark-datasets/eval_set/240629.1_eval_small_with_GT/MTG'
for split,old in files.items():
    forced=load(root/f'{split}.json');records=load(old)
    small_count=0;substituted=0
    assert len(forced)==len(records)
    for row,alt in zip(records,forced):
        assert row.keys()==alt.keys() and all(row[k]==alt[k] for k in row if k not in ['spk','annot','refsha'])
        for v in (row,alt):assert sha(Path(v['annot']))==v['refsha']
        if alt['annot'].endswith('.json'):
            assert alt==row
            continue
        substituted+=1
        if split=='holdout':continue
        assert load(small/row['id']/'gt_transcription.json')==load(Path(row['annot']))
        small_count+=1
    print(split,'records',len(records),'rttm',substituted,'same parsed eval_small transcript',small_count if split!='holdout' else 'N/A')
