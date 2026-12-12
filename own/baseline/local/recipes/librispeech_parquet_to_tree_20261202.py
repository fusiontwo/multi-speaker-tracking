"""Write LibriSpeech FLAC files from HF openslr/librispeech_asr parquet shards into the original directory layout
(<root>/<subset>/<speaker>/<chapter>/<utt>.flac + <speaker>-<chapter>.trans.txt), bytes unchanged.
Usage: <python with pyarrow> -I recipes/librispeech_parquet_to_tree_20261202.py <shard dir> <out root> <subset name>
"""
import collections
import os
import sys

import pyarrow.parquet as pq

shards, root, subset = sys.argv[1], sys.argv[2], sys.argv[3]
trans = collections.defaultdict(list)
n = 0
for shard in sorted(os.listdir(shards)):
    if not shard.endswith('.parquet'):
        continue
    table = pq.read_table(os.path.join(shards, shard), columns=['audio', 'text', 'speaker_id', 'chapter_id', 'id'])
    for row in table.to_pylist():
        utt = row['id']
        spk, chap, _ = utt.split('-')
        assert int(spk) == row['speaker_id'] and int(chap) == row['chapter_id']
        assert os.path.basename(row['audio']['path']) == utt + '.flac'
        d = os.path.join(root, subset, spk, chap)
        os.makedirs(d, exist_ok=True)
        path = os.path.join(d, utt + '.flac')
        if not os.path.exists(path):
            with open(path + '.tmp', 'wb') as f:
                f.write(row['audio']['bytes'])
            os.replace(path + '.tmp', path)
        trans[(spk, chap)].append((utt, row['text']))
        n += 1
for (spk, chap), lines in trans.items():
    with open(os.path.join(root, subset, spk, chap, '%s-%s.trans.txt' % (spk, chap)), 'w') as f:
        f.writelines('%s %s\n' % x for x in sorted(lines))
print(subset, 'utterances', n, 'speakers', len({s for s, _ in trans}), 'chapters', len(trans))
