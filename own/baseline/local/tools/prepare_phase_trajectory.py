"""Read the LOCATA Task 3 NAO poses, then optionally recover the recording identified from Figure 4."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import shutil
import struct
import tempfile
import zlib

from remotezip import RemoteZip
from verify_audio_archive import fetch_range

BASE = Path(__file__).resolve().parents[1]
ROOT = (BASE/'.artifacts').resolve()
DEST = ROOT/'data/phase-locata-task3'

parser = argparse.ArgumentParser()
parser.add_argument('--recording', help='Recover raw audio, timestamps and VAD for a split/recording directory.')
parser.add_argument('--destination',type=Path,default=DEST)
parser.add_argument('--required-time',action='store_true',help='also recover the official tracking validity and time grid')
parser.add_argument('--locked-members',action='store_true',help='Use verified ZIP offsets and raw SHA-256 for the six evaluation assets.')
args = parser.parse_args()


def compressed_member(archive,entry):
    offset=entry['header_offset']
    length=entry['compressed_bytes']
    size=archive['bytes']
    url=archive['url']
    end=min(size,offset+min(1<<20,length+4096))
    first=fetch_range(url,size,offset,end-1)
    assert first[:4]==b'PK\x03\x04' and struct.unpack_from('<H',first,8)[0]==8
    name,extra=struct.unpack_from('<HH',first,26)
    start=30+name+extra
    assert start<=len(first) and first[30:30+name].decode()==entry['file']
    stop=offset+start+length
    starts=range(end,stop,1<<20)
    def part(pos):
        return fetch_range(url,size,pos,min(stop,pos+(1<<20))-1)
    with ThreadPoolExecutor(max_workers=6) as pool:
        data=first[start:start+length]+b''.join(pool.map(part,starts))
    assert len(data)==length
    return data


def locked_recording(split):
    archive=json.loads((BASE/'locks/locata-task3.json').read_text())[split]
    requested_split,recording=args.recording.split('/')
    assert requested_split==split
    prefix=f'{split}/task3/{recording}/benchmark2/'
    selected=[r for r in archive['files'] if r['file'].startswith(prefix)]
    assert len(selected)==6
    store=ROOT/'staging/locata-members'
    store.mkdir(exist_ok=True)
    rows=[]
    for entry in selected:
        rel=Path(entry['file'])
        local=DEST/rel
        target=args.destination/rel
        target.parent.mkdir(parents=True,exist_ok=True)
        if not target.is_file() and local.is_file():
            target.symlink_to(local.resolve(strict=True))
        if not target.is_file():
            packed=store/(entry['sha256']+'.deflate')
            data=packed.read_bytes() if packed.is_file() else compressed_member(archive,entry)
            assert len(data)==entry['compressed_bytes']
            original=zlib.decompress(data,-15)
            assert len(original)==entry['bytes'] and hashlib.sha256(original).hexdigest()==entry['sha256']
            assert f'{zlib.crc32(original):08x}'==entry['crc32']
            if not packed.exists():
                with tempfile.NamedTemporaryFile(dir=store) as temp:
                    temp.write(data)
                    temp.flush()
                    try:
                        packed.hardlink_to(temp.name)
                    except FileExistsError:
                        assert packed.read_bytes()==data
            pending=target.with_suffix(target.suffix+'.partial')
            pending.write_bytes(original)
            pending.replace(target)
        with target.open('rb') as stream:
            assert target.stat().st_size==entry['bytes'] and hashlib.file_digest(stream,'sha256').hexdigest()==entry['sha256']
        rows.append(dict(file=str(rel),sha256=entry['sha256'],bytes=entry['bytes'],crc32=entry['crc32'],url=archive['url']))
        print(rel,flush=True)
    return rows


def acquire(split):
    if args.locked_members:
        if not args.recording or not args.required_time:
            parser.error('--locked-members requires --recording and --required-time')
        return locked_recording(split)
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
