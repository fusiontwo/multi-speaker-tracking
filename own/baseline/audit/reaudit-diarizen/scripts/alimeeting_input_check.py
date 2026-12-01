"""Decode the 20 AliMeeting far FLAC inputs and hash their interleaved int16 PCM; compare with data/alimeeting/manifest.json
(pcm_sha256, frames, channels) and, when present, with the RIFF data-chunk sha256 of the official archive members
(out/alimeeting_archive_hashes.json), including the sha256 of channel 0 alone. Usage: <python with soundfile> -I alimeeting_input_check.py <artifacts> <audit out> <out.json>"""
import hashlib, json, sys
from pathlib import Path
import soundfile as sf
root, od, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
man = json.loads((root / 'data/alimeeting/manifest.json').read_text())
arch_p = od / 'alimeeting_archive_hashes.json'
arch = json.loads(arch_p.read_text()) if arch_p.is_file() else {}
pair = json.loads((Path(__file__).resolve().parents[3] / 'evidence/inputs/diarizen-alimeeting-pair.json').read_text())['meetings']
res = dict(archive_url=man['url'], archive_sha256_recorded=man['archive_sha256'], crc64_recorded=man['crc64_ecma'], files={})
for r in man['files']:
    if not r['member'].startswith('Test_Ali/Test_Ali_far/audio_dir/'):
        continue
    p = root / 'data/alimeeting' / r['file']
    h = hashlib.sha256(); frames = 0
    with sf.SoundFile(p) as f:
        info = (f.channels, f.samplerate, f.subtype)
        for b in f.blocks(blocksize=262144, dtype='int16'):
            h.update(b.tobytes()); frames += len(b)
    a = arch.get(r['member'], {})
    res['files'][Path(r['member']).stem] = dict(file=str(p), channels=info[0], rate=info[1], subtype=info[2], frames=frames,
        pcm_sha256=h.hexdigest(), manifest_pcm_equal=h.hexdigest() == r['pcm_sha256'], manifest_frames_equal=frames == r['frames'],
        archive_member_sha256=a.get('sha256'), archive_equals_manifest_wav=a.get('sha256') == r['original_wav_sha256'] if a else None,
        archive_pcm_equal=a.get('pcm_sha256') == h.hexdigest() if a else None,
        archive_channel0_sha256=a.get('channel0_sha256'), equals_archive_channel0=a.get('channel0_sha256') == h.hexdigest() if a else None,
        package_microphone1_pcm_sha256=pair.get(Path(r['member']).stem, {}).get('microphone1_pcm_sha256'))
    print(Path(r['member']).stem, res['files'][Path(r['member']).stem]['manifest_pcm_equal'], frames, info, flush=True)
json.dump(res, open(out, 'w'), indent=1)
