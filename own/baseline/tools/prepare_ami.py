"""Extract intact session audio from checksum-pinned AMI test archives."""
import argparse
import hashlib
import io
import json
from pathlib import Path

import pyarrow.parquet as pq
import soundfile as sf

BASE = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument('shards', type=Path)
parser.add_argument('output', type=Path)
parser.add_argument('--split',choices=['test','dev'],default='test')
args = parser.parse_args()
lock = json.loads((BASE / 'locks'/('ami-audio.json' if args.split=='test' else 'ami-dev-ihm.json')).read_text())
roster = set((BASE/'.artifacts/src/ami/lists'/(args.split+'.meetings.txt')).read_text().split())
entries = []
for shard in lock['files']:
    path = args.shards / shard['rfilename']
    with path.open('rb') as stream:
        assert hashlib.file_digest(stream, 'sha256').hexdigest() == shard['lfs']['sha256'], path
    condition = path.parent.name
    for batch in pq.ParquetFile(path).iter_batches(columns=['audio'], batch_size=1):
        audio = batch['audio'][0].as_py()
        filename = Path(audio['path']).name
        session = filename.split('.')[0]
        assert session in roster, filename
        info = sf.info(io.BytesIO(audio['bytes']))
        assert info.samplerate == 16000 and info.channels == 1, (filename, info)
        dest = args.output / condition / filename
        dest.parent.mkdir(exist_ok=True, parents=True)
        dest.write_bytes(audio['bytes'])
        entries.append(dict(session=session, channel=condition, file=str(dest.relative_to(args.output)),
                            sha256=hashlib.sha256(audio['bytes']).hexdigest(), frames=info.frames))
for channel in (['ihm','sdm'] if args.split=='test' else ['ihm']):
    ids = [e['session'] for e in entries if e['channel'] == channel]
    assert len(ids) == len(roster) and set(ids) == roster
(args.output / 'manifest.json').write_text(json.dumps(entries,indent=2)+'\n')
print(len(entries), 'raw recordings')
