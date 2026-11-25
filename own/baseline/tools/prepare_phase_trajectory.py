"""Read the LOCATA Task 3 NAO poses, then optionally recover the recording identified from Figure 4."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import shutil
import zlib

from remotezip import RemoteZip

BASE = Path(__file__).resolve().parents[1]
ROOT = (BASE/'.artifacts').resolve()
DEST = ROOT/'data/phase-locata-task3'

parser = argparse.ArgumentParser()
parser.add_argument('--recording', help='Recover raw audio, timestamps and VAD for a split/recording directory.')
parser.add_argument('--destination',type=Path,default=DEST)
parser.add_argument('--required-time',action='store_true',help='also recover the official tracking validity and time grid')
args = parser.parse_args()


def acquire(split):
    url = f'https://zenodo.org/records/3630471/files/{split}.zip'
    result = []
    with RemoteZip(url,initial_buffer_size=4<<20,support_suffix_range=False,timeout=60) as archive:
        for e in archive.infolist():
            rel = Path(e.filename)
            if e.is_dir() or rel.parts[:2]!=(split,'task3') or len(rel.parts)!=5 or rel.parts[3]!='benchmark2':
                continue
            directory = '/'.join([split,rel.parts[2]])
            if args.recording and directory!=args.recording:
                continue
            need = rel.name.startswith(('position_source_','position_array_'))
            if args.recording:
                need = need or rel.name.startswith(('VAD_benchmark2_','audio_array_'))
                need = need or (args.required_time and rel.name=='required_time.txt')
            if not need:
                continue
            target = args.destination / rel
            target.parent.mkdir(exist_ok=True,parents=True)
            if not target.is_file():
                tmp = target.with_suffix('.partial')
                existing = DEST/rel
                with (existing.open('rb') if existing.is_file() else archive.open(e)) as stream, tmp.open('wb') as output:
                    shutil.copyfileobj(stream,output,length=1<<20)
                tmp.replace(target)
            digest = hashlib.sha256()
            size = crc = 0
            with target.open('rb') as stream:
                while block:=stream.read(1<<20):
                    size += len(block)
                    digest.update(block)
                    crc = zlib.crc32(block,crc)
            assert size==e.file_size and crc==e.CRC
            result.append(dict(file=str(rel),sha256=digest.hexdigest(),bytes=size,crc32=f'{crc:08x}',url=url))
            print(rel,flush=True)
    return result


splits = [args.recording.split('/')[0]] if args.recording else ['dev','eval']
assert set(splits)<={'dev','eval'}
with ThreadPoolExecutor(len(splits)) as pool:
    rows = [r for items in pool.map(acquire,splits) for r in items]
assert len({r['file'] for r in rows})==len(rows) and rows
if args.recording:
    assert any(r['file'].endswith('/audio_array_benchmark2.wav') for r in rows)
else:
    assert len({Path(r['file']).parent for r in rows})==8 and len(rows)==16
name = args.recording.replace('/','-')+'.json' if args.recording else 'manifest.json'
(args.destination/name).write_text(json.dumps(rows,indent=2)+'\n')
