"""PhaseCoder research preprocessing (PROTOCOL.md "Registered 2026-11-30 23:03 KST: PHASE 5", item 3): continuous synthetic
streams with known directions, for the causal common gain. Helper of recipes/phasecoder_research_20261130.py.

Runs in .artifacts/env/spatex (pyroomacoustics 0.9.0, soundfile); never imports the model.
  python -I -B recipes/phasecoder_research_scenes.py SETTINGS.json OUTDIR
SETTINGS (written and, for the holdout, frozen before generation) fixes everything; the generator is deterministic.

Stream i (product over geometries x levels x snrs, in that order), rng = numpy.random.default_rng([seed, i]):
- room: uniform dims in [room_min, room_max] m, RT60 uniform in rt60_range (pyroomacoustics inverse Sabine);
- array: 'nao_8' (LOCATA NAO microphones 1-8, array frame), 'starss23_4' (colab), or 'random' (n uniform in
  random_mics, positions uniform in a ball of diameter uniform in random_diameter_m: the paper's training rule);
  centroid uniform in the room with margin_m from the walls, height uniform in centroid_z;
- 3 utterances drawn from the listed LibriSpeech speakers (all their utterances >= 2 s, sorted), each cut to max_utt_s,
  each from its own static direction: azimuth uniform in [-180, 180), distance uniform in distance_m, height offset uniform
  in source_dz_m (re-drawn until inside the room with 0.3 m margin);
- timeline: lead_s silence, utt1, pause[0], utt2, pause[1], utt3, tail_s silence;
- speech mask: 10 ms blocks of the dry utterance with RMS >= (95th-percentile block RMS - mask_db), at their timeline place;
- level: the reverberant speech is scaled so that its RMS over mask samples and all microphones = level dBFS;
- noise: independent white Gaussian noise per microphone, RMS = level - snr dB, everywhere.
"""
import hashlib
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
import numpy as np
import pyroomacoustics as pra
import soundfile as sf
from scipy.signal import fftconvolve

PKG = Path(__file__).resolve().parents[1]
ART = PKG / '.artifacts'
LIBRI = ART / 'data/libri-verified/LibriSpeech/test-clean'
FS = 16000
STARSS23 = np.array([[0.0243, 0.0243, 0.0241], [0.0243, -0.0243, -0.0241],
                     [-0.0243, 0.0243, -0.0241], [-0.0243, -0.0243, 0.0241]])


def sha256_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def library(speakers, min_s):
    out = []
    for spk in speakers:
        for f in sorted((LIBRI / spk).rglob('*.flac')):
            info = sf.info(str(f))
            if info.frames >= min_s * FS:
                out.append(f)
    return out


def geometry(kind, rng, s, nao):
    if kind == 'nao_8':
        return nao.copy()
    if kind == 'starss23_4':
        return STARSS23.copy()
    assert kind == 'random'
    n = int(rng.integers(s['random_mics'][0], s['random_mics'][1] + 1))
    r = rng.uniform(*s['random_diameter_m']) / 2
    pts = []
    while len(pts) < n:
        p = rng.uniform(-r, r, 3)
        if np.linalg.norm(p) <= r:
            pts.append(p)
    return np.array(pts)


def main():
    settings_path, out = Path(sys.argv[1]), Path(sys.argv[2])
    s = json.loads(settings_path.read_text())
    out.mkdir(parents=True, exist_ok=False)
    nao = np.array(json.loads((ART / 'outputs/phasecoder-trackb-20261130/A/recordings.json').read_text())[0]['mic_coordinates_m'])
    files = library(s['speakers'], 2.0)
    meta = dict(settings=s, settings_sha256=sha256_file(settings_path), generator_sha256=sha256_file(Path(__file__)),
                pyroomacoustics=pra.__version__, numpy=np.__version__, library_files=len(files), streams=[])
    i = 0
    for gkind in s['geometries']:
        for level in s['levels_dbfs']:
            for snr in s['snrs_db']:
                rng = np.random.default_rng([s['seed'], i])
                dims = rng.uniform(s['room_min'], s['room_max'])
                rt60 = float(rng.uniform(*s['rt60_range']))
                e_abs, max_order = pra.inverse_sabine(rt60, dims)
                coords = geometry(gkind, rng, s, nao)
                m = s['margin_m']
                centre = np.array([rng.uniform(m, dims[0] - m), rng.uniform(m, dims[1] - m), rng.uniform(*s['centroid_z'])])
                mics = centre + coords - coords.mean(axis=0)
                pause = list(s['pauses_s'])
                segs, total = [], int(s['lead_s'] * FS)
                picks = rng.choice(len(files), size=3, replace=False)
                for u, fi in enumerate(picks):
                    x, sr = sf.read(str(files[fi]), dtype='float64')
                    assert sr == FS
                    x = x[:int(s['max_utt_s'] * FS)]
                    while True:
                        az = float(rng.uniform(-180, 180))
                        d = float(rng.uniform(*s['distance_m']))
                        dz = float(rng.uniform(*s['source_dz_m']))
                        src = centre + np.array([d * np.cos(np.radians(az)), d * np.sin(np.radians(az)), dz])
                        if np.all(src > 0.3) and np.all(src < dims - 0.3):
                            break
                    room = pra.ShoeBox(dims, fs=FS, materials=pra.Material(e_abs), max_order=max_order)
                    room.add_source(src)
                    room.add_microphone_array(pra.MicrophoneArray(mics.T, FS))
                    room.compute_rir()
                    y = np.stack([fftconvolve(x, np.asarray(room.rir[c][0]))[:len(x)] for c in range(len(coords))], axis=1)
                    blk = x[:len(x) // 160 * 160].reshape(-1, 160)
                    brms = 20 * np.log10(np.sqrt(np.mean(blk ** 2, axis=1)) + 1e-12)
                    act = np.repeat(brms >= np.percentile(brms, 95) - s['mask_db'], 160)
                    act = np.concatenate([act, np.zeros(len(x) - len(act), bool)])
                    # azimuth about the centroid (paper App. B eq. 7), array frame = room frame here
                    truth = float(np.degrees(np.arctan2(src[1] - centre[1], src[0] - centre[0])))
                    segs.append(dict(start=total, y=y, act=act, azimuth_deg=truth, file=str(files[fi].relative_to(ART)),
                                     distance_m=d, dz_m=dz))
                    total += len(x) + (int(pause[u] * FS) if u < 2 else 0)
                total += int(s['tail_s'] * FS)
                M = len(coords)
                sig = np.zeros((total, M))
                mask = np.zeros(total, np.uint8)
                seg_id = -np.ones(total, np.int8)
                for u, g in enumerate(segs):
                    sig[g['start']:g['start'] + len(g['y'])] += g['y']
                    mask[g['start']:g['start'] + len(g['act'])] = g['act']
                    seg_id[g['start']:g['start'] + len(g['y'])] = u
                speech_rms = np.sqrt(np.mean(sig[mask == 1] ** 2))
                sig *= 10 ** (level / 20) / speech_rms
                noise = rng.standard_normal(sig.shape) * 10 ** ((level - snr) / 20)
                sig = (sig + noise).astype(np.float32)
                name = f'stream{i:03d}.npz'
                np.savez(out / name, audio=sig, mask=mask, segment=seg_id,
                         azimuth_deg=np.array([g['azimuth_deg'] for g in segs]), mic_coordinates_m=coords)
                meta['streams'].append(dict(file=name, sha256=sha256_file(out / name), index=i, geometry=gkind, mics=M,
                                            level_dbfs=level, snr_db=snr, room_dims_m=dims.tolist(), rt60_s=rt60,
                                            rir_max_order=int(max_order), centroid_m=centre.tolist(), samples=int(total),
                                            utterances=[{k: v for k, v in g.items() if k not in ('y', 'act')} for g in segs]))
                print(name, gkind, level, snr, M, total / FS, flush=True)
                i += 1
    (out / 'streams.json').write_text(json.dumps(meta, indent=1) + '\n')


if __name__ == '__main__':
    main()
