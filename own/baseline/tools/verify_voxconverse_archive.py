"""Compare the 232 inference inputs to the publisher's checksummed VoxConverse test WAVs."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import struct
import tempfile
import zipfile
import zlib

import numpy as np
import soundfile as sf
from verify_audio_archive import OrderedRanges, fetch_range


base = Path(__file__).resolve().parents[1]
dataset = (base/'.artifacts').resolve()/'data/voxconverse'
publication = 'https://mm.kaist.ac.kr/datasets/voxconverse/'
url = publication+'data/voxconverse_test_wav.zip'
size = 4272764397
expected_md5 = '834558bbd9b1ffd2d4893181556ceddd'
roster = {r['uid']:r for r in json.loads((dataset/'manifest.json').read_text())}
parser = argparse.ArgumentParser()
parser.add_argument('--restore-inputs',action='store_true',help='Regenerate missing FLAC inputs from the publisher WAV and the archived inference hash.')
args = parser.parse_args()
if args.restore_inputs:
    (dataset/'audio').mkdir(exist_ok=True)
tail = fetch_range(url,size,size-65557,size-1)
with tempfile.TemporaryFile() as directory:
    directory.seek(size-len(tail))
    directory.write(tail)
    with zipfile.ZipFile(directory) as archive:
        members = [i for i in archive.infolist() if Path(i.filename).parent.as_posix()=='voxconverse_test_wav'
                   and i.filename.endswith('.wav')]
assert len(members)==len(roster)==232 and {Path(i.filename).stem for i in members}==set(roster)

stream = OrderedRanges(url,size)
rows = {}
offset = 0
with io.BufferedReader(stream,1<<20) as source:
    for entry in sorted(members,key=lambda i:i.header_offset):
        gap = entry.header_offset-offset
        assert gap>=0 and len(source.read(gap))==gap
        header = source.read(30)
        assert header[:4]==b'PK\x03\x04' and entry.compress_type==zipfile.ZIP_DEFLATED
        name_length, extra_length = struct.unpack_from('<HH',header,26)
        assert source.read(name_length).decode()==entry.filename
        assert len(source.read(extra_length))==extra_length
        payload = zlib.decompress(source.read(entry.compress_size),-15)
        assert len(payload)==entry.file_size and zlib.crc32(payload)==entry.CRC
        offset = entry.header_offset+30+name_length+extra_length+entry.compress_size
        uid = Path(entry.filename).stem
        local = dataset/'audio'/(uid+'.flac')
        if args.restore_inputs and not local.exists():
            pcm,sr = sf.read(io.BytesIO(payload),dtype='int16')
            with tempfile.NamedTemporaryFile(suffix='.flac',dir=local.parent,delete=False) as scratch:
                temp = Path(scratch.name)
            try:
                sf.write(temp,pcm,sr,subtype='PCM_16')
                with temp.open('rb') as f:
                    assert hashlib.file_digest(f,'sha256').hexdigest()==roster[uid]['lossless_sha256']
                temp.replace(local)
            finally:
                temp.unlink(missing_ok=True)
        with local.open('rb') as f:
            assert hashlib.file_digest(f,'sha256').hexdigest()==roster[uid]['lossless_sha256']
        hashes = [hashlib.sha256(),hashlib.sha256()]
        differences = 0
        with sf.SoundFile(io.BytesIO(payload)) as wav, sf.SoundFile(local) as flac:
            assert wav.samplerate==flac.samplerate==16000 and wav.channels==flac.channels==1
            assert wav.subtype==flac.subtype=='PCM_16'
            assert wav.frames==flac.frames==roster[uid]['frames']
            for original, rendered in zip(wav.blocks(blocksize=65536,dtype='int16'),flac.blocks(blocksize=65536,dtype='int16'),strict=True):
                hashes[0].update(original.astype('<i2',copy=False).tobytes())
                hashes[1].update(rendered.astype('<i2',copy=False).tobytes())
                differences += int(np.count_nonzero(original!=rendered))
            rows[uid] = dict(frames=wav.frames,original_wav_sha256=hashlib.sha256(payload).hexdigest(),
                             original_crc32=f'{entry.CRC:08x}',original_pcm_sha256=hashes[0].hexdigest(),
                             inference_pcm_sha256=hashes[1].hexdigest(),inference_flac_sha256=roster[uid]['lossless_sha256'],
                             different_sample_values=differences)
        print(len(rows),uid,differences,flush=True)
    while source.read(1<<20):
        pass
stream.pool.shutdown()
assert stream.md5.hexdigest()==expected_md5 and len(rows)==232
report = dict(publisher=publication,url=url,archive_md5=expected_md5,archive_sha256=stream.sha.hexdigest(),
              bytes=size,files=len(rows),samples=sum(r['frames'] for r in rows.values()),
              different_sample_values=sum(r['different_sample_values'] for r in rows.values()),recordings=rows)
(base/'evidence/inputs/voxconverse-original-pcm.json').write_text(json.dumps(report,indent=2)+'\n')
print({k:v for k,v in report.items() if k!='recordings'},flush=True)
