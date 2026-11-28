"""Re-hash every input audio source recorded by the 12 scored runs (recordings.json) and compare with the recorded
sha256 and with the data locks; AISHELL-4: channel-0 int16 PCM sha256 of each 8-channel FLAC versus B's staged
microphone-1 PCM and A's routed microphone1-pcm WAVs; VoxConverse: CRC32 of each publisher WAV (for the publisher
zip central directory).  Streams in blocks (low RAM).

Run: CUDA_VISIBLE_DEVICES= nice -n 19 ionice -c3 <env/community python> -I input_hashes.py <repo> <out.json>
"""
import hashlib, json, sys, zlib
from pathlib import Path
import soundfile as sf

BASE = Path(sys.argv[1]).resolve(); OUT = Path(sys.argv[2]); ROOT = (BASE / '.artifacts').resolve(); O = ROOT / 'outputs'
RUNS = ['community-benchmark-sdm', 'community-benchmark-independent-sdm', 'community-benchmark-ihm', 'community-benchmark-independent-ihm',
        'community-benchmark-aishell4', 'community-benchmark-independent-aishell4', 'community-benchmark-alimeeting-channel1',
        'community-benchmark-independent-alimeeting-channel1', 'community-benchmark-voxconverse', 'community-benchmark-independent-voxconverse',
        'community-benchmark-ava-excerpts', 'community-benchmark-independent-ava-excerpts']


def file_hash(p, crc=False):
    h = hashlib.sha256(); c = 0
    with open(p, 'rb') as s:
        for b in iter(lambda: s.read(1 << 22), b''):
            h.update(b)
            if crc: c = zlib.crc32(b, c)
    return h.hexdigest(), ('%08x' % c if crc else None)


def ch0_pcm(p):
    h = hashlib.sha256()
    with sf.SoundFile(p) as f:
        for blk in f.blocks(blocksize=1 << 18, dtype='int16', always_2d=True):
            h.update(blk[:, 0].astype('<i2').tobytes())
    return h.hexdigest()


def mono_pcm(p):
    h = hashlib.sha256()
    with sf.SoundFile(p) as f:
        assert f.channels == 1
        for blk in f.blocks(blocksize=1 << 18, dtype='int16'):
            h.update(blk.astype('<i2').tobytes())
    return h.hexdigest()


cache, res = {}, dict(runs={})
for run in RUNS:
    recs = json.load(open(O / run / 'recordings.json'))
    bad = []
    for r in recs:
        src = r['source']
        if src not in cache:
            cache[src] = file_hash(src, crc='voxconverse' in src)
        if cache[src][0] != r['input_sha256']: bad.append(r['uri'])
    res['runs'][run] = dict(recordings=len(recs), source_hash_mismatch=bad, unique_sources=len({r['source'] for r in recs}))
    print(run, len(recs), 'mismatch', bad, flush=True)
# data locks
aish = {Path(f['rfilename']).name: f['lfs']['sha256'] for f in json.load(open(BASE / 'locks/aishell4.json'))['files'] if f.get('lfs')}
res['aishell4_lock_mismatch'] = [s for s, (h, _) in cache.items() if '/aishell4/' in s and aish.get(Path(s).name) != h]
vox = json.load(open(BASE / 'evidence/inputs/voxconverse-original-pcm.json'))['recordings']
res['voxconverse'] = {Path(s).stem: dict(sha256=h, crc32=c, size=Path(s).stat().st_size, evidence_sha_ok=vox[Path(s).stem]['original_wav_sha256'] == h,
                                         evidence_crc_ok=vox[Path(s).stem]['original_crc32'] == c) for s, (h, c) in cache.items() if 'voxconverse' in s}
ami_e = {e['session']: e['official_wav_sha256'] for e in json.load(open(BASE / 'evidence/inputs/ami-test-ihm-edinburgh.json'))}
ami_s = {Path(e['member']).name.split('.')[0]: e['sha256'] for e in json.load(open(BASE / 'evidence/inputs/ami-sdm-provider.json'))['files']}
res['ami'] = {Path(s).name: dict(sha256=h, matches_repo_official_evidence=(ami_e if 'Mix-Headset' in s else ami_s).get(Path(s).name.split('.')[0]) == h)
              for s, (h, _) in cache.items() if '/ami/' in s}
# AISHELL-4 channel-0 PCM: FLAC originals vs B staged (recordings.json) vs A routed WAVs
B = {r['uri']: r for r in json.load(open(O / 'community-benchmark-independent-aishell4/recordings.json'))}
tr = json.load(open(O / 'community-benchmark-aishell4/microphone1-transport.json'))
ais = {}
for uri, r in B.items():
    p = ch0_pcm(r['source'])
    a_wav = O / 'community-benchmark-aishell4/microphone1-pcm' / f'{uri}.wav'
    ais[uri] = dict(flac_channel0_pcm_sha256=p, B_staged_pcm_sha256=r['seekable_microphone1']['pcm_sha256'],
                    B_equal=p == r['seekable_microphone1']['pcm_sha256'], A_routed=uri in tr['routed'],
                    A_routed_wav_pcm_equal=(mono_pcm(a_wav) == p) if uri in tr['routed'] else None)
    print('aishell', uri, ais[uri]['B_equal'], ais[uri]['A_routed_wav_pcm_equal'], flush=True)
res['aishell4_channel0'] = ais
OUT.write_text(json.dumps(res, indent=1) + '\n')
print('aishell lock mismatch', res['aishell4_lock_mismatch'], 'vox sha ok', sum(v['evidence_sha_ok'] for v in res['voxconverse'].values()),
      'ami ok', sum(v['matches_repo_official_evidence'] for v in res['ami'].values()), len(res['ami']))
