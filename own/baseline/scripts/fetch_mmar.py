"""Acquire every original MMAR audio file with pinned LFS and member hashes."""
import hashlib
import json
from pathlib import Path
import tarfile
import time
import requests
import soundfile as sf
from evaluation.io import digest, read_jsonl, write_jsonl

REVISION='3bd051123480e80d273ae9e8e9f1653f49010ac7'
SHA256='a84cea951de2e4ef9fbf23a003a7f6a4e319df7d62bf3a36c4f09efc56612c12'
SIZE=2983578514
URL=f'https://huggingface.co/datasets/BoJack/MMAR/resolve/{REVISION}/mmar-audio.tar.gz'


def main():
    root=Path('data_external/mmar');root.mkdir(parents=True,exist_ok=True)
    from scripts.mmar_archive_view import ensure_audio
    ensure_audio()
    archive=root/'mmar-audio.tar.gz'
    if not archive.exists():
        part=archive.with_suffix('.gz.partial');start=time.perf_counter();n=0;hasher=hashlib.sha256()
        with requests.get(URL,stream=True,timeout=(30,60)) as response:
            response.raise_for_status()
            with part.open('wb') as f:
                for chunk in response.iter_content(4*1024*1024):
                    f.write(chunk);hasher.update(chunk);n+=len(chunk)
                    if n%(128*1024*1024)==0:print(json.dumps(dict(downloaded_bytes=n,seconds=time.perf_counter()-start)),flush=True)
        if n!=SIZE or hasher.hexdigest()!=SHA256:raise RuntimeError('Original archive LFS size/hash mismatch')
        part.rename(archive)
    if archive.stat().st_size!=SIZE or digest(archive)!=SHA256:raise RuntimeError('Archive checksum mismatch')
    metadata=Path('docs/sources/mmar/MMAR-meta.jsonl');rows=read_jsonl(metadata)
    # Official IDs are annotation keys, not filenames: 46 use an explicitly
    # different audio_path (including multi_segment and reversed clips).
    expected={Path(r['audio_path']).name:r for r in rows}
    if len(expected)!=len(rows) or len(rows)!=1000:raise ValueError('Unexpected MMAR benchmark inventory')
    audio=root/'audio';audio.mkdir(exist_ok=True);inventory=[];seen=set()
    with tarfile.open(archive,'r:gz') as tar:
        for member in tar:
            if not member.isfile():continue
            name=Path(member.name).name
            if name not in expected:continue
            if name in seen:raise ValueError('Duplicate annotated audio member')
            seen.add(name);target=audio/name
            content=tar.extractfile(member).read()
            if len(content)!=member.size:raise IOError('Truncated member')
            member_hash=hashlib.sha256(content).hexdigest()
            if target.exists():
                if digest(target)!=member_hash:raise ValueError('Existing extracted file differs')
            else:target.write_bytes(content)
            info=sf.info(target)
            inventory.append(dict(id=expected[name]['id'],audio_path=str(target),sha256=member_hash,
                bytes=member.size,archive_member=member.name,sample_rate=info.samplerate,
                channels=info.channels,frames=info.frames,duration_seconds=info.duration,subtype=info.subtype))
    if seen!=set(expected):raise ValueError('Some annotated MMAR files are absent')
    inventory.sort(key=lambda row:row['id']);write_jsonl(root/'audio_manifest.jsonl',inventory)
    provenance=dict(status='complete_original_MMAR_audio_acquisition',hf_revision=REVISION,
        archive_url=URL,archive_sha256=SHA256,archive_bytes=SIZE,audio_files=len(inventory),
        metadata_path=str(metadata),metadata_sha256=digest(metadata),
        filename_authority='Exact audio_path from pinned author metadata',
        id_filename_differences=sum(Path(r['audio_path']).stem!=r['id'] for r in rows),
        metadata_source=json.loads(Path('docs/sources/mmar/provenance.json').read_text()),
        audio_manifest_sha256=digest(root/'audio_manifest.jsonl'),
        duration_range_seconds=[min(r['duration_seconds'] for r in inventory),max(r['duration_seconds'] for r in inventory)],
        total_audio_seconds=sum(r['duration_seconds'] for r in inventory),
        code_sha256=digest(__file__))
    (root/'provenance.json').write_text(json.dumps(provenance,indent=2));print(json.dumps(provenance),flush=True)


if __name__=='__main__':main()
