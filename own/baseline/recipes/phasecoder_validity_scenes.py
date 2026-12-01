"""PhaseCoder output validity (PROTOCOL.md "Registered 2026-11-30 22:15 KST: PHASE 4", item 2): synthetic scenes with
known directions (configuration data). Helper of recipes/phasecoder_validity_20261130.py.

Runs in .artifacts/env/spatex (pyroomacoustics 0.9.0 and soundfile; the PhaseCoder environment has neither); it never
imports the model. Writes .artifacts/outputs/phasecoder-validity-20261130/scenes/{geometry}-{room}.npz and scenes.json.

Scene design (fixed before any model output on them was seen):
- Speech: LibriSpeech test-clean (the paper's training corpus is LibriSpeech, section 3.2; test-clean is held out from
  its training splits), the first 4 speakers in lexicographic order of the speaker directory, of each the first utterance
  (lexicographic) that is at least 4 s long; 16 kHz float samples as read by soundfile.
- Windows: per utterance the 2 highest-energy 4000-sample windows on the grid 4000 k (k >= 2) of the dry signal; each
  window is simulated with 0.5 s of preceding speech (reverberation history) and stored with 176 context samples on
  each side (4352 samples = the Track B input; the central 4000 samples are the 250 ms frame).
- Geometries: the colab's STARSS23 tetrahedron (4 mics) and the LOCATA NAO microphones 1-8 in the array's own frame
  (the Track B coordinates, identical in all 31 recordings), both in metres, channel order = coordinate order.
- Rooms: anechoic (ShoeBox, max_order 0) and reverberant 6 x 5 x 3 m with RT60 0.45 s (pyroomacoustics inverse
  Sabine; the paper's training RIRs have mean RT60 0.47 s, section 3.2). Array centroid at (3.0, 2.5, 1.5) m.
- Directions: azimuth -180, -170, ..., 170 deg (36, the class centres of the signed grid), elevation 0 relative to the
  centroid, distance 1.5 m, azimuth = atan2(y, x) of the source about the centroid (paper Appendix B eq. 7).
Amplitudes are the simulator's (1/(4 pi r) propagation); levels are set later by the runner.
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
OUT = ART / 'outputs/phasecoder-validity-20261130/scenes'
LIBRI = ART / 'data/libri-verified/LibriSpeech/test-clean'
TRACKB_RECORDINGS = ART / 'outputs/phasecoder-trackb-20261130/A/recordings.json'
FS = 16000
FRAME, CTX, PAD = 4000, 4352, 176
HISTORY = 8000
ROOM_DIM = np.array([6.0, 5.0, 3.0])
CENTRE = np.array([3.0, 2.5, 1.5])
RT60 = 0.45
DIST = 1.5
AZIMUTHS = np.arange(-180, 180, 10)
STARSS23 = np.array([[0.0243, 0.0243, 0.0241], [0.0243, -0.0243, -0.0241],
                     [-0.0243, 0.0243, -0.0241], [-0.0243, -0.0243, 0.0241]])


def sha256_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def sha256_array(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def utterances():
    rows = []
    for spk in sorted(p for p in LIBRI.iterdir() if p.is_dir())[:4]:
        for f in sorted(spk.rglob('*.flac')):
            x, sr = sf.read(str(f), dtype='float64')
            assert sr == FS and x.ndim == 1
            if len(x) >= 4 * FS:
                rows.append(dict(file=str(f.relative_to(ART)), sha256=sha256_file(f), samples=len(x), signal=x))
                break
    assert len(rows) == 4
    return rows


def windows(x):
    k = np.arange(2, (len(x) - FRAME - PAD) // FRAME)
    energy = np.array([np.sum(x[i * FRAME:(i + 1) * FRAME] ** 2) for i in k])
    best = k[np.argsort(-energy, kind='stable')[:2]]
    return sorted(int(i * FRAME) for i in best)


def rirs(mics, room, az):
    if room == 'anechoic':
        r = pra.ShoeBox(ROOM_DIM, fs=FS, max_order=0)
    else:
        e_abs, max_order = pra.inverse_sabine(RT60, ROOM_DIM)
        r = pra.ShoeBox(ROOM_DIM, fs=FS, materials=pra.Material(e_abs), max_order=max_order)
    src = CENTRE + DIST * np.array([np.cos(np.radians(az)), np.sin(np.radians(az)), 0.0])
    r.add_source(src)
    r.add_microphone_array(pra.MicrophoneArray(mics.T, FS))
    r.compute_rir()
    return [np.asarray(r.rir[m][0], dtype=np.float64) for m in range(mics.shape[0])], src


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    nao = np.array(json.loads(TRACKB_RECORDINGS.read_text())[0]['mic_coordinates_m'])
    for row in json.loads(TRACKB_RECORDINGS.read_text()):
        assert np.max(np.abs(np.array(row['mic_coordinates_m']) - nao)) < 1e-9
    geometries = dict(starss23_4=STARSS23, nao_8=nao)
    utts = utterances()
    for u in utts:
        u['window_starts'] = windows(u['signal'])
    meta = dict(fs=FS, frame=FRAME, context=CTX, pad=PAD, history=HISTORY, room_dim=ROOM_DIM.tolist(),
                centre=CENTRE.tolist(), rt60_target=RT60, distance_m=DIST, azimuths_deg=AZIMUTHS.tolist(),
                pyroomacoustics=pra.__version__, numpy=np.__version__,
                trackb_recordings_json=dict(file=str(TRACKB_RECORDINGS.relative_to(PKG)), sha256=sha256_file(TRACKB_RECORDINGS)),
                utterances=[{k: v for k, v in u.items() if k != 'signal'} for u in utts], files={})
    for gname, coords in geometries.items():
        mics = CENTRE + (coords - coords.mean(axis=0))
        for room in ('anechoic', 'reverb'):
            X, D, U, W = [], [], [], []
            rir_hash = {}
            for az in AZIMUTHS:
                h, src = rirs(mics, room, az)
                rir_hash[int(az)] = hashlib.sha256(b''.join(np.asarray(v, '<f8').tobytes() for v in h)).hexdigest()
                for ui, u in enumerate(utts):
                    for s in u['window_starts']:
                        ex = u['signal'][s - HISTORY:s + FRAME + PAD]
                        y = np.stack([fftconvolve(ex, hm)[:len(ex)] for hm in h], axis=1)
                        X.append(y[HISTORY - PAD:HISTORY + FRAME + PAD].astype(np.float32))
                        D.append(az); U.append(ui); W.append(s)
            X = np.stack(X)
            assert X.shape[1:] == (CTX, coords.shape[0])
            name = f'{gname}-{room}.npz'
            np.savez(OUT / name, waveforms=X, azimuth_deg=np.array(D, dtype=np.float64), utterance=np.array(U),
                     window_start=np.array(W), mic_coordinates_m=coords)
            meta['files'][name] = dict(sha256=sha256_file(OUT / name), windows=int(len(X)), waveforms_sha256=sha256_array(X),
                                      rir_sha256=rir_hash,
                                      rir_max_order=0 if room == 'anechoic' else int(pra.inverse_sabine(RT60, ROOM_DIM)[1]))
            print(name, X.shape, flush=True)
    (OUT / 'scenes.json').write_text(json.dumps(meta, indent=1) + '\n')


if __name__ == '__main__':
    main()
