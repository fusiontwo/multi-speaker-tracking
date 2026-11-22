"""Verify the complete original gzip and retain test WAVs as losslessly reconstructible RIFF."""
import base64
import gzip
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import tarfile
import numpy as np
import soundfile as sf
from scripts.rsl_release_inventory import ROOT, OUT, URL, SPEECH
from scripts.rsl_lossless_cache import envelope,reconstruct
from scripts.acquire_librispeech460_local import HashingReader
from evaluation.http_range_stream import RangeStream
from evaluation.io import digest


def cache_test(wav, sha, source):
    metadata=wav.with_suffix('.riff.json')
    flac=wav.with_suffix('.flac')
    if metadata.exists():
        saved=json.loads(metadata.read_text())
        if saved['original_sha256']!=sha or hashlib.sha256(reconstruct(saved,flac)).hexdigest()!=sha:
            raise ValueError('Different previous RSL lossless copy')
        return
    data=wav.read_bytes()
    if hashlib.sha256(data).hexdigest()!=sha:
        raise ValueError('Changed downloaded RSL file')
    prefix,pcm,suffix=envelope(data)
    audio,sr=sf.read(wav,dtype='int16',always_2d=True)
    if audio.astype('<i2',copy=False).tobytes()!=pcm:
        raise ValueError('Unhandled original PCM packing')
    temp=flac.with_suffix('.flac.tmp')
    sf.write(temp,audio,sr,subtype='PCM_16',format='FLAC')
    record=dict(original_sha256=sha,flac_sha256=digest(temp),sample_rate=sr,shape=list(audio.shape),
                prefix=base64.b64encode(prefix).decode(),suffix=base64.b64encode(suffix).decode(),
                source_member=source,original_bytes=len(data),flac_bytes=temp.stat().st_size)
    if reconstruct(record,temp)!=data:
        raise ValueError('RIFF round trip differs')
    temp.replace(flac)
    tmp=metadata.with_suffix('.tmp');tmp.write_text(json.dumps(record,indent=2)+'\n');tmp.replace(metadata)


def main():
    plan=json.loads((OUT/'protocol.json').read_text())
    if plan['url']!=URL or plan['runner_sha256']!=digest('scripts/rsl_release_inventory.py'):
        raise ValueError('Changed original inventory protocol')
    original=OUT/'members.jsonl.partial'
    archive=OUT/'members.pre_reset.fragment'
    if original.exists() and not archive.exists():
        shutil.copyfile(original,archive)
    work=OUT/'members.recovery.jsonl.partial'
    n=kept=0
    with work.open('w') as rows, RangeStream(URL,connections=6,chunk_bytes=4*1024**2) as remote:
        if remote.length!=plan['bytes']:
            raise ValueError('Archive size differs')
        reader=HashingReader(remote)
        with gzip.GzipFile(fileobj=reader) as gz:
            with tarfile.open(fileobj=gz,mode='r|',bufsize=512*1024) as tar:
                for item in tar:
                    if not item.isfile():
                        continue
                    path=PurePosixPath(item.name)
                    if path.is_absolute() or '..' in path.parts:
                        raise ValueError('Unsafe original member')
                    marked=any(s.lower().startswith(('eval','test','challenge')) for s in path.parts)
                    m=SPEECH.fullmatch(path.name)
                    keep=bool(m and m[3].upper()=='F001' and int(m[4])==16) or marked or path.suffix.lower() in ('.txt','.csv','.md','.tsv','.json','.pdf')
                    dest=ROOT/path
                    compressed=marked and path.suffix.lower()=='.wav' and 'test_data' in path.parts
                    known=(dest.with_suffix('.riff.json').exists() if compressed else dest.is_file())
                    tmp=dest.with_suffix(dest.suffix+'.recovering')
                    sink=None
                    if keep and not known:
                        dest.parent.mkdir(parents=True,exist_ok=True)
                        sink=tmp.open('wb')
                    h=hashlib.sha256()
                    with tar.extractfile(item) as stream:
                        try:
                            while data:=stream.read(2**20):
                                h.update(data)
                                if sink:sink.write(data)
                        finally:
                            if sink:sink.close()
                    sha=h.hexdigest()
                    if keep:
                        if sink:
                            if tmp.stat().st_size!=item.size or digest(tmp)!=sha:
                                raise ValueError('Changed acquisition scratch')
                            tmp.replace(dest)
                        if compressed:
                            cache_test(dest,sha,item.name)
                            if sink:dest.unlink()
                        elif digest(dest)!=sha:
                            raise ValueError('Existing retained audio differs')
                        kept+=1
                    rows.write(json.dumps(dict(path=path.as_posix(),bytes=item.size,sha256=sha,retained=keep,explicit_evaluation_name=marked))+'\n')
                    n+=1
                    if keep or n%500==0:
                        rows.flush();print(n,kept,reader.bytes,item.name,flush=True)
            while gz.read(2**20):pass
        while reader.read(2**20):pass
        if reader.bytes!=plan['bytes'] or reader.md5.hexdigest()!=plan['official_MD5']:
            raise ValueError('Whole release checksum mismatch')
    work.replace(OUT/'members.jsonl')
    receipt=dict(members=n,retained=kept,archive_sha256=reader.sha.hexdigest(),official_md5=reader.md5.hexdigest(),bytes=reader.bytes,
        protocol_sha256=digest(OUT/'protocol.json'),inventory_sha256=digest(OUT/'members.jsonl'),transport=digest(__file__),
        storage='Original file hashes. Test WAVs available through byte-exact RIFF reconstruction from lossless FLAC, one recording at a time.')
    file=OUT/'complete.tmp';file.write_text(json.dumps(receipt,indent=2)+'\n');file.replace(OUT/'complete.json')


if __name__=='__main__':
    main()
