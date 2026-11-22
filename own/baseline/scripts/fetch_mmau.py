"""Pinned original MMAU test-mini parquet and author metadata consistency audit."""
import hashlib
import io
import json
from pathlib import Path
import re
import time
import requests
import soundfile as sf
from evaluation.io import digest,write_jsonl

REV='ccd9696c0111ea7060827598f310558df0b71b0a'
SHA='54b76f440db843546f9ad49a1518cc22371f63a266f034ba6bd4343b7b6fde86'
SIZE=1213407227
URL=f'https://huggingface.co/datasets/gamma-lab-umd/MMAU-test-mini/resolve/{REV}/test_mini.parquet'


def main():
    import pyarrow.parquet as pq
    root=Path('data_external/mmau');root.mkdir(exist_ok=True)
    archive=root/'test_mini.parquet'
    if not archive.exists():
        tmp=archive.with_suffix('.partial');n=0;h=hashlib.sha256();start=time.monotonic()
        with requests.get(URL,stream=True,timeout=(30,60)) as response:
            response.raise_for_status()
            with tmp.open('wb') as f:
                for chunk in response.iter_content(4*1024*1024):
                    f.write(chunk);h.update(chunk);n+=len(chunk)
                    if n%(128*1024*1024)==0:print(json.dumps(dict(bytes=n,seconds=time.monotonic()-start)),flush=True)
        if n!=SIZE or h.hexdigest()!=SHA:raise ValueError('Official parquet size/hash mismatch')
        tmp.replace(archive)
    if archive.stat().st_size!=SIZE or digest(archive)!=SHA:raise ValueError('Cached parquet changed')
    original=json.loads(Path('docs/sources/mmau/mmau-test-mini.json').read_text());expected={x['id']:x for x in original}
    manifest=[];seen=set();mismatches=[];metadata=[]
    for batch in pq.ParquetFile(archive).iter_batches(batch_size=16):
        for row in batch.to_pylist():
            attrs=json.loads(row['other_attributes']);key=attrs['id'];item=expected[key]
            if key in seen:raise ValueError('Duplicate question ID')
            seen.add(key)
            strip=lambda text:re.sub(r'^\([A-Z]\) ','',text)
            for field,value in [('question',row['instruction']),('choices',[strip(x) for x in row['choices']]),('answer',strip(row['answer']))]:
                if value!=item[field]:mismatches.append(dict(id=key,field=field,hf=value,git=item[field]))
            audio=row['context'];content=audio['bytes']
            if content is None:raise ValueError('Original embedded audio missing')
            # Preserve exact encoded bytes; no waveform transcoding or downmix.
            path=root/'audio'/f'{key}.wav';path.parent.mkdir(exist_ok=True)
            audio_sha=hashlib.sha256(content).hexdigest()
            if path.exists() and digest(path)!=audio_sha:raise ValueError('Cached audio changed')
            if not path.exists():path.write_bytes(content)
            info=sf.info(io.BytesIO(content))
            manifest.append(dict(id=key,audio_path=str(path),sha256=audio_sha,bytes=len(content),
                sample_rate=info.samplerate,channels=info.channels,frames=info.frames,duration_seconds=info.duration,subtype=info.subtype))
            metadata.append(dict(item,audio_path=str(path)))
    if seen!=set(expected) or len(seen)!=1000:raise ValueError('Expected all 1,000 test-mini examples')
    (root/'annotation_audit.json').write_text(json.dumps(dict(examples=len(seen),mismatches=mismatches),indent=2))
    if mismatches:raise ValueError('HF embedded annotations differ from author metadata; inspect before evaluation')
    write_jsonl(root/'audio_manifest.jsonl',sorted(manifest,key=lambda x:x['id']))
    write_jsonl(root/'metadata.jsonl',metadata)
    proof=dict(status='complete_original_MMAU_test_mini_acquisition',hf_revision=REV,archive_url=URL,
        parquet_sha256=SHA,parquet_bytes=SIZE,source=json.loads(Path('docs/sources/mmau/source.json').read_text()),
        items=len(seen),matching_metadata_fields=['question','choices','answer'],
        audio_manifest_sha256=digest(root/'audio_manifest.jsonl'),metadata_sha256=digest(root/'metadata.jsonl'),
        author_metadata_sha256=digest('docs/sources/mmau/mmau-test-mini.json'),
        native_audio_seconds=sum(x['duration_seconds'] for x in manifest),
        long_clips=sum(x['duration_seconds']>30 for x in manifest),code_sha256=digest(__file__))
    (root/'provenance.json').write_text(json.dumps(proof,indent=2));print(json.dumps(proof),flush=True)


if __name__=='__main__':main()
