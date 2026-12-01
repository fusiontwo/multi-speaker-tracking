"""VoxConverse test inputs: decode every FLAC of data/voxconverse/audio, hash its int16 PCM, compare with the RIFF data chunk
sha256 of the publisher's voxconverse_test_wav.zip members (out/voxconverse_archive_hashes.json) and with the manifest's
lossless_sha256. Usage: <python with soundfile> -I voxconverse_input_check.py <artifacts> <audit out> <out.json>"""
import hashlib, json, sys
from pathlib import Path
import soundfile as sf
root, od, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
rows = json.loads((root / 'data/voxconverse/manifest.json').read_text())
ap = od / 'voxconverse_archive_hashes.json'
arch = json.loads(ap.read_text()) if ap.is_file() else {}
members = {Path(k).stem: v for k, v in arch.get('members', {}).items() if not Path(k).name.startswith('._')}
res = dict(archive_md5=arch.get('md5'), archive_sha256=arch.get('sha256'), archive_wav_members=len(members), rows=len(rows), files={})
for r in rows:
    p = root / 'data/voxconverse/audio' / (r['uid'] + '.flac')
    fsha = hashlib.sha256(p.read_bytes()).hexdigest()
    h = hashlib.sha256()
    with sf.SoundFile(p) as f:
        info = (f.channels, f.samplerate, f.subtype)
        for b in f.blocks(blocksize=1 << 20, dtype='int16'):
            h.update(b.tobytes())
    m = members.get(r['uid'], {})
    res['files'][r['uid']] = dict(format=info, flac_sha256_equals_manifest=fsha == r['lossless_sha256'], pcm_sha256=h.hexdigest(),
                                  archive_pcm_equal=(m.get('pcm_sha256') == h.hexdigest()) if m else None, archive_crc_ok=m.get('crc32_ok'),
                                  archive_fmt=m.get('fmt'))
f = res['files'].values()
res['summary'] = dict(flac_hash_equal_manifest=sum(x['flac_sha256_equals_manifest'] for x in f), pcm_equal_archive=sum(bool(x['archive_pcm_equal']) for x in f),
                      formats=sorted({str(x['format']) for x in f}), archive_formats=sorted({str(x['archive_fmt']) for x in f}))
json.dump(res, open(out, 'w'), indent=1); print(res['archive_md5'], res['summary'])
