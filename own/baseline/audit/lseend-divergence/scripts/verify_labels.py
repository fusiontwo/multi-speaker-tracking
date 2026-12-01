"""Check LabelOnly (common.py) against the official diarization_dataset.KaldiDiarizationDataset.__getfulllabel__
on one stored recording whose 8 kHz WAV is regenerated with the run's own ffmpeg command
(recipes/lseend_ami.py:32-33) and must hash-equal the stored pcm_8k_wav_sha256.
Usage: python -I verify_labels.py SPLIT UID WORKDIR OUT.json"""
import json, subprocess, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import OUT, ROOT, DD, load_cfg, label_set, sha  # noqa: E402
import numpy as np  # noqa: E402

split, uid, work, out = sys.argv[1], sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4])
run = OUT / f'lseend-native-{split}'
rec = {r['uid']: r for r in json.loads((run / 'recordings.json').read_text())}[uid]
manifest = {r['session']: r for r in json.loads((ROOT / 'data' / ('ami' if split == 'test' else 'ami-dev') / 'manifest.json').read_text()) if r['channel'] == 'ihm'}
raw = ROOT / 'data' / ('ami' if split == 'test' else 'ami-dev') / manifest[uid]['file']
assert sha(raw) == rec['raw_sha256']
work.mkdir(parents=True, exist_ok=True)
wav = work / f'{uid}.wav'
if not wav.exists():
    subprocess.run(['ffmpeg', '-nostdin', '-loglevel', 'error', '-i', str(raw), '-af', 'aresample=8000:resampler=soxr',
                    '-c:a', 'pcm_s16le', str(wav)], check=True)
wav_ok = sha(wav) == rec['pcm_8k_wav_sha256']
# one-recording Kaldi dir: stored text files filtered to uid, wav.scp -> regenerated wav
kd = work / f'kaldi-{uid}'
kd.mkdir(exist_ok=True)
for name in ('segments', 'utt2spk', 'reco2dur'):
    lines = [l for l in (run / name).read_text().splitlines() if (l.split()[1] if name == 'segments' else l.split()[0].rsplit('-', 1)[0] if name == 'utt2spk' else l.split()[0]) == uid]
    (kd / name).write_text('\n'.join(lines) + '\n')
(kd / 'wav.scp').write_text(f'{uid} {wav}\n')
cfg = load_cfg(kd)
d = cfg['data']
official = DD.KaldiDiarizationDataset(data_dir=str(kd), chunk_size=d['chunk_size'], context_size=d['context_recp'],
                                      input_transform=d['feat_type'], frame_size=d['feat']['win_length'],
                                      frame_shift=d['feat']['hop_length'], subsampling=d['subsampling'],
                                      rate=d['feat']['sample_rate'], label_delay=d['label_delay'],
                                      n_speakers=d['num_speakers'], use_last_samples=d['use_last_samples'], shuffle=d['shuffle'])
T_off, r1 = official.__getfulllabel__(0)
T_rep, r2 = label_set(kd, cfg).__getfulllabel__(0)
res = dict(split=split, uid=uid, regenerated_wav_sha256=sha(wav), stored_pcm_8k_wav_sha256=rec['pcm_8k_wav_sha256'],
           wav_hash_equal=wav_ok, official_shape=list(T_off.shape), replica_shape=list(T_rep.shape),
           identical=bool(r1 == r2 and T_off.shape == T_rep.shape and bool((T_off == T_rep).all())),
           label_frames_active=int(T_off.sum()), chunk=list(official.chunk_indices[0]))
out.write_text(json.dumps(res, indent=1) + '\n')
print(res)
