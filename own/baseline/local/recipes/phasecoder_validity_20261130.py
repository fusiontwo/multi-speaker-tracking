"""PhaseCoder output validity (official 6M encoder, CPU): PROTOCOL.md "Registered 2026-11-30 22:15 KST: PHASE 4", item 2.

Question: are the released encoder's outputs valid, and is the model used correctly? Track B (registered 11:38, signed grid
adopted 12:02) fed 4352-sample inputs and let the no-source class win the full argmax on 98 % of scored LOCATA frames.

Data split (registered): configuration data = synthetic scenes with known directions (recipes/phasecoder_validity_scenes.py),
the official colab demo, LOCATA dev Task 1/2 (5 recordings); validation data = LOCATA eval Task 1/2 (26 recordings), used
once, after `freeze` has written the configuration with a timestamp. A setting is adopted only when the official code, the
colab or the paper specifies it; everything else is a labelled diagnostic.

Subcommands (run with .artifacts/env/phasecoder/bin/python -I -B; CPU only):
  facts      official evidence table (file:line, verified against the files) and model-free facts (STFT frame counts,
             colab demo level, LOCATA frame levels on dev)
  colab      the colab demo (cells 9-15) as written, with the checkpoint copy; frame-count and level diagnostics
  synthetic  known-direction scenes: input length (33 vs 35 STFT frames), level sweep, noise, non-speech inputs,
             channel order / units, class-to-angle grids
  dev        LOCATA dev Task 1/2: candidate configuration, Track B input (must equal the stored Track B posteriors) and
             diagnostics
  freeze     write the configuration (timestamp, runner SHA-256) before any validation-data use
  eval       LOCATA eval Task 1/2, once, exactly the frozen configuration and its pre-declared diagnostics
  record     evidence/inputs/phasecoder-validity-20261130.json
Reuses (by import, read only) recipes/phasecoder_trackb_20261130.py: paths, LOCATA reference/truth/VAD parsing,
the official-module import with hash checks, the loader fingerprint.
"""
import argparse
import datetime
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import tarfile

sys.dont_write_bytecode = True
PKG = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PKG / 'recipes'))
import phasecoder_trackb_20261130 as tb  # noqa: E402  (read-only reuse)

ENV = (tb.ART / 'env/phasecoder').resolve()
OUT = tb.ART / 'outputs/phasecoder-validity-20261130'
SCENES = OUT / 'scenes'
EVIDENCE = PKG / 'evidence/inputs/phasecoder-validity-20261130.json'
FROZEN = OUT / 'frozen-configuration.json'
TRACKB_A = tb.OUT / 'A'
PAPER_TAR = tb.ART / 'docs/phasecoder-v2-source.tar.gz'
PAPER_PMLR = tb.ART / 'docs/phasecoder-pmlr.txt'
COLAB = tb.PRISTINE / 'colabs/localization_demo_colab.ipynb'
FRAME, CTX, PAD = tb.FRAME, tb.CONTEXT, tb.PAD          # 4000, 4352, 176
NO_SOURCE = 37
MIN_MEM_KB = 20 * 1024 * 1024
LEVELS_DBFS = [-70, -64, -58, -52, -46, -40, -34, -28, -22, -16, -10]
NOISE_SPEECH_DBFS = [-40, -28]
SNRS_DB = [20, 10, 0]
NONSPEECH_DBFS = [-90, -80, -70, -60, -50, -40, -30, -20, -10]
DIAG_LEVELS_DBFS = [-40, -28]
DEV_GAINS_DB = [10, 20, 30, 40]
FRAMENORM_DBFS = -28.0
GRIDS = {  # class j -> degrees
    'signed': lambda j: -180.0 + 10.0 * j,                        # paper App. B eq. 7 + 11/12 (inference), adopted 12:02
    'colab': lambda j: 360.0 * j / 37.0,                          # colab cell 15 np.linspace(0, 360, 37, endpoint=False)
    'colab_plus180': lambda j: (360.0 * j / 37.0 + 180.0) % 360,  # diagnostic only
    'tenj_vmin0': lambda j: 10.0 * j,                             # Track B registered secondary (v_min = 0)
}

# ----------------------------------------------------------------------------------------------- official evidence
# Every row: the file, 1-based line(s) and a verbatim fragment that `facts` checks is on that line.
P = 'phasecoder_jax/'
EVIDENCE_TABLE = [
    # 1 amplitude / normalisation
    dict(item='1 amplitude', file=P + 'utils.py', line=38, text='rear = jnp.moveaxis(',
         fact='get_mag_phase_features goes from the waveform straight to the STFT (lines 38-55): no normalisation, gain '
              'or level-dependent step anywhere in the feature path'),
    dict(item='1 amplitude', file=P + 'utils.py', line=48, text='mag = jax.numpy.abs(tf_bins)',
         fact='magnitude features are linear |STFT| (no log, no per-frame scaling): they scale with input gain; '
              'phase features (line 47) do not'),
    dict(item='1 amplitude', file=P + 'checkpoint_utils.py', line=117, text='mic_embeddings = jnp.asarray(mic_embeddings)',
         fact='eval_step (lines 95-131) passes the features to the model unchanged'),
    dict(item='1 amplitude', file='colabs/localization_demo_colab.ipynb', line=203,
         text='source_signal = np.sin(2 * np.pi * freq_hz * t)',
         fact='colab demo source: unit-amplitude 440 Hz sine (RMS -3 dBFS) plus 0.01 white noise (line 211); no scaling'),
    dict(item='1 amplitude', file='colabs/localization_demo_colab.ipynb', line=224,
         text='# audio = wav_data[:total_samples].astype(np.float32)',
         fact='colab real-WAV option: scipy wavfile samples cast to float32 with no normalisation (a float WAV such as '
              'LOCATA stays in [-1, 1]; an int16 WAV would arrive at +-32768 scale)'),
    dict(item='1 amplitude', paper='example_paper.tex', line=196, text='Slice of four microphone channels raw audio',
         fact='paper Figure 2 shows the raw input waveform with amplitudes about +-0.03 (fraction of full scale); the paper '
              'states no input normalisation or level anywhere'),
    dict(item='1 amplitude', paper='example_paper.tex', line=507, text='A constant gain of 10~dB was added to all audio',
         fact='the only gain in the paper is for the Gemma (mono) transcription input of the LLM benchmarks, not for the '
              'encoder'),
    dict(item='1 amplitude', paper='example_paper.tex', line=275,
         text='we apply a 5\\% dropout rate to the speech source (resulting in silence)',
         fact='training: no-source examples are speech-dropped snippets (silence or distractor-only); speech level and RIR '
              'scaling are not given'),
    # 2 sampling rate / STFT
    dict(item='2 rate/STFT', file=P + 'model_hparams.py', line=45, text='num_frames: int = 33',
         fact='HParams.num_frames = 33 "Number of STFT frames in each inference" (line 30)'),
    dict(item='2 rate/STFT', file=P + 'model_hparams.py', line=46, text='window_size: int = 256',
         fact='window 256, hop 128 (line 47)'),
    dict(item='2 rate/STFT', file=P + 'utils.py', line=41, text='_, _, tf_bins = jax.scipy.signal.stft(',
         fact='jax.scipy.signal.stft defaults (Hann window, boundary="zeros", padded=True): 4000 samples -> 33 frames, '
              '4352 samples -> 35 frames (measured by `facts`)'),
    dict(item='2 rate/STFT', paper='example_paper.tex', line=220, text='This process yields 33 STFT frames (a total of 250~ms)',
         fact='paper: 256-sample Hann, 128 hop, 16 kHz, 33 STFT frames = 250 ms per model input'),
    dict(item='2 rate/STFT', file='README.md', line=60, text='#    Expected sample rate: 16000 Hz', fact='README: 16 kHz'),
    dict(item='2 rate/STFT', file='colabs/localization_demo_colab.ipynb', line=192,
         text='total_samples = (num_frames - 1) * hparams.hop_size + hparams.window_size',
         fact='colab computes 4352 samples for "num_frames windows" (lines 188-191), ignoring the STFT boundary padding; '
              'through the official get_mag_phase_features this gives 35 frames, not the 33 its own comment expects (line 248)'),
    dict(item='2 rate/STFT', file='colabs/localization_demo_colab.ipynb', line=248,
         text='# Expected: (1, num_frames, window_size // 2 + 1, 2 * num_mics)', fact='colab states the intended 33 frames'),
    dict(item='2/3 layout', file=P + 'phasecoder_model.py', line=225, text='mic_positional_embedding = jnp.repeat(',
         fact='microphone embeddings are repeated num_frames times (lines 224-227) and added to the frame-major patch '
              'sequence (lines 233-238, 249): patch (f, m) receives the embedding of microphone (f*M + m) // F, so the '
              'embedding layout depends on the number of STFT frames F; the released checkpoint matches this layout '
              '(release synthetic control 2.81 deg, the jnp.tile variant 35 deg)'),
    # 3 geometry / channel order
    dict(item='3 geometry', file='README.md', line=45, text='# 2. Define microphone positions (Cartesian coordinates in meters).',
         fact='coordinates in metres, one row per channel in channel order'),
    dict(item='3 geometry', file=P + 'phasecoder_model.py', line=398, text='xc, yc, zc = find_centroid_of_mics(receiver_loc)',
         fact='embeddings use positions relative to the centroid (lines 398-413); the azimuth frame is the frame the '
              'coordinates are given in'),
    dict(item='3 geometry', paper='example_paper.tex', line=345, text='We use the first 8 microphones',
         fact='LOCATA: NAO microphones 1-8'),
    # 4 class-to-angle
    dict(item='4 grid', file='colabs/localization_demo_colab.ipynb', line=290,
         text='azimuth_bins_deg = np.linspace(0, 360, num_azimuth_bins, endpoint=False)', fact='colab grid 360 j / 37'),
    dict(item='4 grid', paper='example_paper.tex', line=610, text='\\phi_{\\text{rad}} = \\operatorname{atan2}(y_s - c_y, x_s - c_x)',
         fact='training label: signed atan2 about the centroid'),
    dict(item='4 grid', paper='example_paper.tex', line=633, text='g_j = v_{\\min} + j \\cdot \\frac{v_{\\max} - v_{\\min}}{M - 1}',
         fact='endpoint-inclusive grid; v_min/v_max not stated (signed -180..180 is an inference)'),
    # 5 decoding
    dict(item='5 decoding', file=P + 'phasecoder_model.py', line=266, text='return [nnx.softmax(azimuth), nnx.softmax(dist)',
         fact='the model already returns softmax probabilities over 38 classes'),
    dict(item='5 decoding', file='colabs/localization_demo_colab.ipynb', line=292,
         text='pred_azimuth_idx = int(np.argmax(azimuth_np))', fact='colab decodes argmax over all 38 classes'),
    dict(item='5 decoding', file='colabs/localization_demo_colab.ipynb', line=300,
         text='No source detected (confidence: {azimuth_np[pred_azimuth_idx]:.3f})',
         fact='argmax = 37 -> "No source detected", no direction; no threshold or renormalisation anywhere (lines 293-300)'),
    dict(item='5 decoding', file='README.md', line=75, text='# azimuth:   (batch, 38) softmax over 360',
         fact='README: 37 directions + no-source; README decodes np.argmax over all 38 (line 79)'),
    dict(item='5 decoding', paper='example_paper.tex', line=257, text='An extra label is added to each class to indicate the absence of speech',
         fact='paper: class 37 = absence of speech'),
    # 6 speech frames / 7 alignment
    dict(item='6/7 frames', paper='example_paper.tex', line=349,
         text='Both metrics are evaluated on 250~ms non-overlapping audio frames where speech is detected',
         fact='non-overlapping 250 ms frames (4000 samples at 16 kHz), "where speech is detected" (detector unspecified)'),
    dict(item='6/7 frames', paper='example_paper.tex', line=364,
         text='Because PhaseCoder performs inference on independent 250~ms audio segments',
         fact='each inference is an independent 250 ms segment (no wider context)'),
]


# ----------------------------------------------------------------------------------------------- utilities
def rel(path):
    """Path for the record: relative to the package, with .artifacts/ for the (symlinked) artifacts tree."""
    path = Path(path)
    try:
        return str(path.relative_to(PKG))
    except ValueError:
        return '.artifacts/' + str(path.relative_to(tb.ART))


def ensure_env():
    if Path(sys.prefix).resolve() != ENV:
        raise SystemExit(f'run with {ENV}/bin/python -I -B (got {sys.prefix})')
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == '' and os.environ.get('JAX_PLATFORMS') == 'cpu', \
        'export CUDA_VISIBLE_DEVICES= JAX_PLATFORMS=cpu'


def mem_guard():
    with open('/proc/meminfo') as f:
        for line in f:
            if line.startswith('MemAvailable:'):
                kb = int(line.split()[1])
                if kb < MIN_MEM_KB:
                    raise SystemExit(f'STOP: MemAvailable {kb} kB < 20 GiB')
                return kb


def now_kst():
    return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=9))).isoformat(timespec='seconds')


def write_json(path, doc):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(doc, indent=1, sort_keys=False, default=float) + '\n')


def receipt(name, extra=None):
    doc = dict(subcommand=name, python=sys.executable, argv=sys.argv, utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
               kst=now_kst(), cpu_affinity=sorted(os.sched_getaffinity(0)), nice=os.nice(0),
               env={k: os.environ.get(k) for k in ('CUDA_VISIBLE_DEVICES', 'JAX_PLATFORMS', 'OMP_NUM_THREADS',
                                                   'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'XLA_FLAGS')},
               runner_sha256=tb.sha256(Path(__file__).resolve()), mem_available_kb_start=mem_guard())
    if extra:
        doc.update(extra)
    write_json(OUT / f'command-{name}.json', doc)
    return doc


def paper_lines():
    with tarfile.open(PAPER_TAR) as t:
        return t.extractfile('example_paper.tex').read().decode('utf-8').splitlines()


def dbfs(x, axis=None):
    import numpy as np
    return 10.0 * np.log10(np.mean(np.square(x, dtype=np.float64), axis=axis) + 1e-30)


def circ(a, b):
    import numpy as np
    return np.abs((np.asarray(a) - np.asarray(b) + 180.0) % 360.0 - 180.0)


class Model:
    """Unmodified official loader / features / eval_step on the Track B checkpoint copy (released files + _METADATA)."""

    def __init__(self):
        import numpy as np
        self.ckpt_before = {str(p.relative_to(tb.CKPT)): tb.sha256(p) for p in sorted(tb.CKPT.rglob('*')) if p.is_file()}
        copy = json.loads((tb.OUT / 'checkpoint-A.json').read_text())['copy_sha256']
        assert self.ckpt_before == copy, 'checkpoint copy differs from checkpoint-A.json'
        self.checkpoint_utils, model_hparams, self.phasecoder_model, self.utils = tb.import_official()
        import jax
        import jax.numpy as jnp
        assert jax.default_backend() == 'cpu' and all(d.platform == 'cpu' for d in jax.devices())
        self.jnp, self.np = jnp, np
        self.hp = model_hparams.HParams()
        self.model = self.checkpoint_utils.load_model(checkpoint_path=tb.CKPT, hparams=self.hp)
        _, digest = tb.state_fingerprint(self.model)
        self.state_digest = digest
        assert digest == json.loads((TRACKB_A / 'loader-check.json').read_text())['state_digest']

    def check_checkpoint_unchanged(self):
        after = {str(p.relative_to(tb.CKPT)): tb.sha256(p) for p in sorted(tb.CKPT.rglob('*')) if p.is_file()}
        assert after == self.ckpt_before, 'checkpoint copy changed'
        return True

    def embeddings(self, coords):
        import numpy as np
        xyz = np_array(coords)
        center = self.phasecoder_model.find_centroid_of_mics(xyz)
        with np.errstate(invalid='ignore'):
            result = self.phasecoder_model.arbitrary_mic_geometry_embeddings(xyz, embedding_dim=self.hp.transformer_embed_dim)
        # The release computes acos(z/r). At r=0 the complete 7*r*MPE term is zero.
        result[np.all(xyz == center, axis=1)] = 0
        if not np.isfinite(result).all():
            raise ValueError('Non-finite PhaseCoder microphone embedding')
        return result

    def features(self, x):
        return self.utils.get_mag_phase_features(self.jnp.array(x), hparams=self.hp)

    def run(self, x, emb, batch=32):
        """x: (N, T, M) float32 -> (N, 38) azimuth posteriors; zero rows pad the last batch (the model is per-example)."""
        np = self.np
        out = []
        for i in range(0, len(x), batch):
            if i % (batch * 16) == 0:
                mem_guard()
            xb = np.asarray(x[i:i + batch], dtype=np.float32)
            n = len(xb)
            if n < batch:
                xb = np.concatenate([xb, np.zeros((batch - n,) + xb.shape[1:], np.float32)])
            az = self.checkpoint_utils.eval_step(self.model, self.features(xb), emb)[0]
            out.append(np.asarray(az)[:n])
        return np.concatenate(out).astype(np.float32)


def np_array(x):
    import numpy as np
    return np.asarray(x, dtype=np.float64)


# ----------------------------------------------------------------------------------------------- metrics
def decode_azimuth(post, frames):
    """Decode all classes and the direction-only head from one intact posterior per frame."""
    import numpy as np
    if post.shape != (frames, NO_SOURCE + 1):
        raise ValueError(f'Expected {frames} rows of 38 azimuth classes, got {post.shape}')
    finite = np.isfinite(post).all(axis=1)
    if not finite.all():
        first = int(np.flatnonzero(~finite)[0])
        raise ValueError(f'Non-finite azimuth posterior at frame {first}')
    return post.argmax(axis=1), post[:, :NO_SOURCE].argmax(axis=1)


def frame_metrics(post, truth_deg, active, nonspeech, grid='signed'):
    """Official decoding (colab): argmax over all 38 classes; class 37 = no source, else a direction on `grid`.

    post (n, 38); truth_deg (n, S); active (n, S) bool (>= 50 % VAD); nonspeech (n,) bool (no VAD sample of any source).
    """
    import numpy as np
    speech = active.any(axis=1)
    arg38, arg37 = decode_azimuth(post, len(truth_deg))
    pred = arg38 != NO_SOURCE
    deg = GRIDS[grid](arg37)
    err = np.where(active, circ(deg[:, None], truth_deg), np.inf).min(axis=1)
    pct = lambda num, den: float(100.0 * num / den) if den else None
    mean = lambda v: float(np.mean(v)) if len(v) else None
    ps, s = pred & speech, int(speech.sum())
    n_ns = int(nonspeech.sum())
    return dict(
        frames=int(len(post)), speech_frames=s, nonspeech_frames=n_ns,
        ambiguous_frames=int((~speech & ~nonspeech).sum()),
        no_source_rate_speech_percent=pct((~pred & speech).sum(), s),
        no_source_rate_nonspeech_percent=pct((~pred & nonspeech).sum(), n_ns),
        detection_precision_percent=pct(ps.sum(), (pred & (speech | nonspeech)).sum()),
        detection_recall_percent=pct(ps.sum(), s),
        localization_coverage_percent=pct(ps.sum(), s),
        gated30_coverage_percent=pct((ps & (err <= 30)).sum(), s),
        conditional_frames=int(ps.sum()),
        conditional_MAE_deg=mean(err[ps]),
        conditional_Acc10_percent=pct((err[ps] <= 10).sum(), int(ps.sum())),
        overall_Acc10_percent=pct((ps & (err <= 10)).sum(), s),
        diagnostic_37way_argmax=dict(note='DIAGNOSTIC ONLY: argmax excluding the no-source class; not localization performance',
                                     MAE_deg=mean(err[speech]), Acc10_percent=pct((err[speech] <= 10).sum(), s)),
        mean_p_no_source_speech=mean(post[speech, NO_SOURCE]),
    )


# ----------------------------------------------------------------------------------------------- facts
def cmd_facts(args):
    import numpy as np
    rc = receipt('facts')
    lines = {}
    rows = []
    paper = paper_lines()
    for e in EVIDENCE_TABLE:
        if 'paper' in e:
            src, got = f"{rel(PAPER_TAR)}!{e['paper']}", paper[e['line'] - 1]
        else:
            path = tb.PRISTINE / e['file']
            if e['file'] not in lines:
                lines[e['file']] = path.read_text().splitlines()
            src, got = str(rel(path)), lines[e['file']][e['line'] - 1]
        ok = e['text'] in got
        rows.append(dict(e, source=src, verified=ok))
        assert ok, (e, got)
    files = {str(rel(tb.PRISTINE / f)): tb.sha256(tb.PRISTINE / f) for f in sorted(lines)}
    files[str(rel(PAPER_TAR))] = tb.sha256(PAPER_TAR)
    pmlr = PAPER_PMLR.read_text()
    pmlr_same = {k: (k in ' '.join(pmlr.split())) for k in ('This process yields 33 STFT', 'non-overlapping audio frames where speech is detected',
                                                           'A constant gain of 10 dB was added to all')}
    # STFT frame counts through the unmodified feature function
    checkpoint_utils, model_hparams, _, utils = tb.import_official()
    import jax.numpy as jnp
    hp = model_hparams.HParams()
    frames = {str(n): int(utils.get_mag_phase_features(jnp.zeros((1, n, 4), jnp.float32), hparams=hp).shape[1])
              for n in (3968, 3969, 4000, 4096, 4097, 4224, 4352)}
    # colab demo level (cell 11, noise excluded and included with seed 0)
    total = (hp.num_frames - 1) * hp.hop_size + hp.window_size
    t = np.linspace(0, total / 16000, total, endpoint=False)
    sine = np.sin(2 * np.pi * 440.0 * t)
    rng = np.random.RandomState(0)
    demo = np.stack([np.roll(sine, 2 * i) + 0.01 * rng.randn(total) for i in range(4)], axis=-1)
    # LOCATA dev frame levels (16 kHz model input, central 250 ms frame), speech vs non-speech
    levels = locata_levels('dev')
    doc = dict(receipt=rc, evidence_table=rows, files_sha256=files, pmlr_camera_ready_has_same_statements=pmlr_same,
               stft_frames_by_input_samples=frames, hparams=dict(num_frames=hp.num_frames, window_size=hp.window_size,
                                                                 hop_size=hp.hop_size),
               colab_demo=dict(samples=total, rms_dbfs=float(dbfs(demo)), peak=float(np.max(np.abs(demo))),
                               sine_rms_dbfs=float(dbfs(sine))),
               locata_dev_levels=levels)
    write_json(OUT / 'facts.json', doc)
    print(json.dumps(dict(frames=frames, colab_demo=doc['colab_demo'], levels=levels['summary']), indent=1))


def locata_levels(split):
    import numpy as np
    from scipy.signal import resample_poly
    dirs, hashes = tb.recordings()
    speech_l, non_l, per = [], [], []
    for rec in [d for d in dirs if d.startswith(split + '/')]:
        pcm8, ref, info, _ = tb.reference(rec, hashes)
        x16 = resample_poly(pcm8, 1, tb.DOWN, axis=0).astype(np.float32)
        n = info['frames']
        lv = dbfs(x16[:n * FRAME].reshape(n, FRAME, 8), axis=(1, 2))
        vf = ref['vad_fraction']
        sp, ns = (vf >= 0.5).any(axis=1), (vf == 0).all(axis=1)
        speech_l += list(lv[sp]); non_l += list(lv[ns])
        per.append(dict(recording=rec, whole_rms_dbfs=float(dbfs(x16)), speech_frame_dbfs_median=float(np.median(lv[sp])) if sp.any() else None,
                        nonspeech_frame_dbfs_median=float(np.median(lv[ns])) if ns.any() else None))
    q = lambda v: dict(n=len(v), min=float(np.min(v)), p10=float(np.percentile(v, 10)), median=float(np.median(v)),
                       p90=float(np.percentile(v, 90)), max=float(np.max(v))) if len(v) else None
    return dict(summary=dict(speech_frames_dbfs=q(speech_l), nonspeech_frames_dbfs=q(non_l)), per_recording=per)


# ----------------------------------------------------------------------------------------------- colab
def cmd_colab(args):
    import numpy as np
    rc = receipt('colab')
    m = Model()
    hp = m.hp
    # cell 9
    mic_positions_cartesian = np.array([[0.0243, 0.0243, 0.0241], [0.0243, -0.0243, -0.0241],
                                        [-0.0243, 0.0243, -0.0241], [-0.0243, -0.0243, 0.0241]])
    num_mics = mic_positions_cartesian.shape[0]
    mic_embeddings = m.phasecoder_model.arbitrary_mic_geometry_embeddings(mic_positions_cartesian, embedding_dim=hp.transformer_embed_dim)
    runs = []
    for seed in range(10):
        # cell 11 (np.random.seed added: the colab's noise is unseeded)
        sample_rate = 16000
        num_frames = hp.num_frames
        total_samples = (num_frames - 1) * hp.hop_size + hp.window_size
        duration_s = total_samples / sample_rate
        t = np.linspace(0, duration_s, total_samples, endpoint=False)
        source_signal = np.sin(2 * np.pi * 440.0 * t)
        np.random.seed(seed)
        audio_channels = []
        for i in range(num_mics):
            delayed = np.roll(source_signal, i * 2)
            delayed += 0.01 * np.random.randn(len(delayed))
            audio_channels.append(delayed)
        audio = np.stack(audio_channels, axis=-1)[np.newaxis, ...].astype(np.float32)
        for variant, x in (('colab_4352_samples', audio), ('first_4000_samples', audio[:, :FRAME])):
            for gain_db in (0, -20, -40, -60):
                xg = (x * np.float32(10 ** (gain_db / 20))).astype(np.float32)
                # cell 13
                mag_phase = m.utils.get_mag_phase_features(m.jnp.array(xg), hparams=hp)
                azimuth, distance, elevation, embeddings = m.checkpoint_utils.eval_step(m.model, mag_phase, mic_embeddings)
                # cell 15
                azimuth_np = np.array(azimuth[0])
                num_azimuth_bins = hp.num_output_azimuths - 1
                azimuth_bins_deg = np.linspace(0, 360, num_azimuth_bins, endpoint=False)
                idx = int(np.argmax(azimuth_np))
                printed = (f'Predicted azimuth: {azimuth_bins_deg[idx]:.1f}° (bin {idx}, confidence: {azimuth_np[idx]:.3f})'
                           if idx < num_azimuth_bins else f'No source detected (confidence: {azimuth_np[idx]:.3f})')
                runs.append(dict(seed=seed, variant=variant, gain_db=gain_db, input_rms_dbfs=float(dbfs(xg)),
                                 feature_shape=list(mag_phase.shape), argmax38=idx, colab_print=printed,
                                 p_no_source=float(azimuth_np[NO_SOURCE]), argmax37=int(np.argmax(azimuth_np[:37])),
                                 signed_grid_deg_of_argmax37=float(-180 + 10 * int(np.argmax(azimuth_np[:37]))),
                                 distance_argmax=int(np.argmax(np.array(distance[0]))),
                                 elevation_argmax=int(np.argmax(np.array(elevation[0]))),
                                 posteriors=azimuth_np.tolist()))
    m.check_checkpoint_unchanged()
    summary = {}
    for r in runs:
        k = f"{r['variant']}@{r['gain_db']}dB"
        s = summary.setdefault(k, dict(runs=0, no_source=0, argmax38=[], input_rms_dbfs=r['input_rms_dbfs'], feature_shape=r['feature_shape']))
        s['runs'] += 1; s['no_source'] += r['argmax38'] == NO_SOURCE; s['argmax38'].append(r['argmax38'])
    doc = dict(receipt=rc, note='colab cells 9, 11 (Option A), 13, 15 as written; the checkpoint copy with _METADATA replaces '
               'the default path (the bare release cannot be restored: evidence/inputs/phasecoder-official-loader-equivalence.json); '
               'np.random.seed added (the colab is unseeded); the progressive delay i*2 samples is not a physical plane wave '
               'for this array (its aperture is under 3.3 samples at 16 kHz), so the demo has no ground-truth direction. '
               'Variants other than colab_4352_samples@0dB are diagnostics.', summary=summary, runs=runs)
    write_json(OUT / 'colab.json', doc)
    print(json.dumps(summary, indent=1))


# ----------------------------------------------------------------------------------------------- synthetic
def load_scenes():
    import numpy as np
    meta = json.loads((SCENES / 'scenes.json').read_text())
    out = {}
    for name, info in meta['files'].items():
        assert tb.sha256(SCENES / name) == info['sha256']
        with np.load(SCENES / name) as z:
            out[name.removesuffix('.npz')] = {k: z[k] for k in z.files}
    return meta, out


def variant_input(w, variant):
    import numpy as np
    if variant == 'ctx4000':
        return w[:, PAD:PAD + FRAME]
    if variant == 'ctx4352':
        return w
    assert variant == 'ctx4000_zeropad4352'
    z = np.zeros_like(w)
    z[:, PAD:PAD + FRAME] = w[:, PAD:PAD + FRAME]
    return z


def synth_summary(post, az, nonspeech=False):
    import numpy as np
    n = len(post)
    truth = az[:, None] if az is not None else np.zeros((n, 1))
    active = np.ones((n, 1), bool) if not nonspeech else np.zeros((n, 1), bool)
    m = frame_metrics(post, truth, active, np.full(n, nonspeech))
    if not nonspeech:
        arg37 = post[:, :NO_SOURCE].argmax(axis=1)
        det = post.argmax(axis=1) != NO_SOURCE
        m['grids_conditional_MAE_deg'] = {g: (float(np.mean(circ(f(arg37[det]), az[det]))) if det.any() else None) for g, f in GRIDS.items()}
        m['grids_37way_MAE_deg_diagnostic'] = {g: float(np.mean(circ(f(arg37), az))) for g, f in GRIDS.items()}
    return m


def cmd_synthetic(args):
    import numpy as np
    rc = receipt('synthetic')
    meta, scenes = load_scenes()
    m = Model()
    post_out, summary = {}, {}
    rng_root = np.random.SeedSequence(20261130)
    for key, sc in scenes.items():
        w, az, coords = sc['waveforms'], sc['azimuth_deg'], sc['mic_coordinates_m']
        emb = m.embeddings(coords)
        rms = np.sqrt(np.mean(np.square(w[:, PAD:PAD + FRAME], dtype=np.float64), axis=(1, 2)))
        unit = (w / rms[:, None, None]).astype(np.float64)      # central frame at 0 dBFS RMS
        # A. level sweep x input length
        for variant in ('ctx4000', 'ctx4352', 'ctx4000_zeropad4352'):
            for L in LEVELS_DBFS:
                x = variant_input((unit * 10 ** (L / 20)).astype(np.float32), variant)
                p = m.run(x, emb)
                post_out[f'{key}|level|{variant}|{L}'] = p
                summary[f'{key}|level|{variant}|{L}'] = synth_summary(p, az)
                print(key, variant, L, summary[f'{key}|level|{variant}|{L}']['no_source_rate_speech_percent'],
                      summary[f'{key}|level|{variant}|{L}']['conditional_MAE_deg'], flush=True)
        # B. additive white noise (independent per channel), speech level fixed, input = ctx4000
        for L in NOISE_SPEECH_DBFS:
            for snr in SNRS_DB:
                rng = np.random.default_rng(rng_root.spawn(1)[0])
                x = (unit * 10 ** (L / 20))[:, PAD:PAD + FRAME]
                x = (x + rng.standard_normal(x.shape) * 10 ** ((L - snr) / 20)).astype(np.float32)
                p = m.run(x, emb)
                post_out[f'{key}|noise|ctx4000|{L}|{snr}'] = p
                summary[f'{key}|noise|ctx4000|{L}|{snr}'] = synth_summary(p, az)
        # C. channel order / units diagnostics (ctx4000)
        M = coords.shape[0]
        rev = np.arange(M)[::-1]
        for L in DIAG_LEVELS_DBFS:
            x = (unit * 10 ** (L / 20))[:, PAD:PAD + FRAME].astype(np.float32)
            for name, xx, cc in (('reverse_channels_and_coordinates', x[:, :, rev], coords[rev]),
                                 ('reverse_channels_only', x[:, :, rev], coords),
                                 ('coordinates_in_cm', x, coords * 100.0)):
                p = m.run(xx, m.embeddings(cc))
                post_out[f'{key}|order|{name}|{L}'] = p
                summary[f'{key}|order|{name}|{L}'] = synth_summary(p, az)
    # D. non-speech inputs: digital silence and independent white noise, both input lengths
    for gname, coords in (('starss23_4', scenes['starss23_4-anechoic']['mic_coordinates_m']), ('nao_8', scenes['nao_8-anechoic']['mic_coordinates_m'])):
        emb = m.embeddings(coords)
        M = coords.shape[0]
        for variant, T in (('ctx4000', FRAME), ('ctx4352', CTX)):
            p = m.run(np.zeros((8, T, M), np.float32), emb)
            post_out[f'{gname}|nonspeech|{variant}|silence'] = p
            summary[f'{gname}|nonspeech|{variant}|silence'] = synth_summary(p, None, nonspeech=True)
            for L in NONSPEECH_DBFS:
                rng = np.random.default_rng(rng_root.spawn(1)[0])
                x = (rng.standard_normal((64, T, M)) * 10 ** (L / 20)).astype(np.float32)
                p = m.run(x, emb)
                post_out[f'{gname}|nonspeech|{variant}|{L}'] = p
                summary[f'{gname}|nonspeech|{variant}|{L}'] = synth_summary(p, None, nonspeech=True)
    m.check_checkpoint_unchanged()
    np.savez(OUT / 'synthetic-posteriors.npz', **{k.replace('|', '__'): v for k, v in post_out.items()})
    doc = dict(receipt=rc, scenes=dict(meta={k: v for k, v in meta.items() if k != 'files'}, files=meta['files']),
               levels_dbfs=LEVELS_DBFS, level_definition='RMS over all channels of the central 4000-sample frame, re full scale 1.0',
               grids={g: [float(f(j)) for j in (0, 1, 18, 36)] for g, f in GRIDS.items()},
               posteriors_file=dict(file=str(rel(OUT / 'synthetic-posteriors.npz')), sha256=tb.sha256(OUT / 'synthetic-posteriors.npz')),
               summary=summary)
    write_json(OUT / 'synthetic.json', doc)


# ----------------------------------------------------------------------------------------------- LOCATA
def locata_split(m, split, variants):
    """Run `variants` {name: (input, gain_db or None, framenorm_dbfs or None)} on every recording of `split`."""
    import numpy as np
    from scipy.signal import resample_poly
    dirs, hashes = tb.recordings()
    target = OUT / f'locata-{split}'
    target.mkdir(parents=True, exist_ok=False)
    rows, used = [], {}
    for rec in [d for d in dirs if d.startswith(split + '/')]:
        mem_guard()
        pcm8, ref, info, u = tb.reference(rec, hashes)
        used.update(u)
        emb = m.embeddings(ref['mic_coordinates_m'])
        x16 = resample_poly(pcm8, 1, tb.DOWN, axis=0).astype(np.float32)          # = tb.model_inputs
        padded = np.zeros((len(x16) + 2 * CTX, 8), np.float32)
        padded[CTX:CTX + len(x16)] = x16
        n = info['frames']
        frames4000 = x16[:n * FRAME].reshape(n, FRAME, 8)
        frames4352 = np.stack([padded[CTX + k * FRAME - PAD:CTX + k * FRAME - PAD + CTX] for k in range(n)])
        level = dbfs(frames4000, axis=(1, 2))
        arrays = dict(vad_fraction=ref['vad_fraction'], truth_paper_deg=ref['truth_paper_deg'], frame_level_dbfs=level,
                      start16=ref['start16'])
        for name, (inp, gain_db, norm) in variants.items():
            x = frames4000 if inp == 'ctx4000' else frames4352
            if gain_db:
                x = (x * np.float32(10 ** (gain_db / 20))).astype(np.float32)
            if norm is not None:
                g = 10 ** ((norm - dbfs(x[:, PAD:PAD + FRAME] if inp == 'ctx4352' else x, axis=(1, 2))) / 20)
                x = (x * g[:, None, None]).astype(np.float32)
            arrays[f'post__{name}'] = m.run(x, emb, batch=1)                    # batch 1, as the colab and Track B
        tag = rec.replace('/benchmark2', '').replace('/', '-')
        with np.load(TRACKB_A / f'{tag}.npz') as z:
            stored = z['posteriors']
            assert np.array_equal(z['vad_fraction'], ref['vad_fraction']) and np.array_equal(z['truth_paper_deg'], ref['truth_paper_deg'])
        arrays['post__trackb_stored'] = stored
        np.savez(target / f'{tag}.npz', **arrays)
        rows.append(dict(recording=rec, tag=tag, frames=n, sources=info['sources'], npz_sha256=tb.sha256(target / f'{tag}.npz'),
                         trackb_input_equals_stored=(bool(np.array_equal(arrays['post__trackb_input'], stored))
                                                     if 'post__trackb_input' in arrays else None)))
        print(rec, n, flush=True)
    write_json(target / 'recordings.json', rows)
    return rows, used


def locata_metrics(split, names):
    import numpy as np
    target = OUT / f'locata-{split}'
    rows = json.loads((target / 'recordings.json').read_text())
    data = []
    for r in rows:
        assert tb.sha256(target / f"{r['tag']}.npz") == r['npz_sha256']
        with np.load(target / f"{r['tag']}.npz") as z:
            data.append((r, {k: z[k] for k in z.files}))
    groups = {f'{split}/all': data, f'{split}/task1': [d for d in data if '/task1/' in d[0]['recording']],
              f'{split}/task2': [d for d in data if '/task2/' in d[0]['recording']]}
    res = {}
    for name in names:
        for grid in ('signed', 'colab'):
            for gname, ds in groups.items():
                post = np.concatenate([a[f'post__{name}'] for _, a in ds])
                # pad source axis to a common width (Task 2 recordings have 2-4 sources)
                S = max(a['vad_fraction'].shape[1] for _, a in ds)
                padf = lambda a, v: np.pad(a, ((0, 0), (0, S - a.shape[1])), constant_values=v)
                vf = np.concatenate([padf(a['vad_fraction'], 0.0) for _, a in ds])
                tr = np.concatenate([padf(a['truth_paper_deg'], 0.0) for _, a in ds])
                res[f'{name}|{grid}|{gname}'] = frame_metrics(post, tr, vf >= 0.5, (vf == 0).all(axis=1), grid=grid)
        res[f'{name}|per_recording'] = {r['recording']: frame_metrics(a[f'post__{name}'], a['truth_paper_deg'], a['vad_fraction'] >= 0.5,
                                                                      (a['vad_fraction'] == 0).all(axis=1)) for r, a in data}
    lv = np.concatenate([a['frame_level_dbfs'] for _, a in data])
    vf_any = np.concatenate([(a['vad_fraction'] >= 0.5).any(axis=1) for _, a in data])
    res['levels_dbfs'] = dict(speech_median=float(np.median(lv[vf_any])), speech_p10=float(np.percentile(lv[vf_any], 10)),
                              speech_p90=float(np.percentile(lv[vf_any], 90)), all_median=float(np.median(lv)))
    return res


DEV_VARIANTS = {
    'candidate_33frames': ('ctx4000', None, None),
    'trackb_input': ('ctx4352', None, None),
    **{f'diag_33frames_gain+{g}dB': ('ctx4000', g, None) for g in DEV_GAINS_DB},
    **{f'diag_35frames_gain+{g}dB': ('ctx4352', g, None) for g in DEV_GAINS_DB},
    f'diag_33frames_framenorm{int(FRAMENORM_DBFS)}dBFS': ('ctx4000', None, FRAMENORM_DBFS),
}


def cmd_dev(args):
    rc = receipt('dev')
    m = Model()
    rows, used = locata_split(m, 'dev', DEV_VARIANTS)
    m.check_checkpoint_unchanged()
    names = list(DEV_VARIANTS) + ['trackb_stored']
    doc = dict(receipt=rc, variants={k: dict(input=v[0], gain_db=v[1], framenorm_dbfs=v[2]) for k, v in DEV_VARIANTS.items()},
               recordings=rows, inputs_sha256=used, metrics=locata_metrics('dev', names))
    write_json(OUT / 'locata-dev.json', doc)
    for k, v in doc['metrics'].items():
        if k.endswith('|signed|dev/all'):
            print(k, {x: (round(y, 2) if isinstance(y, float) else y) for x, y in v.items() if x not in ('diagnostic_37way_argmax',)},
                  'diag37', v['diagnostic_37way_argmax'])


# ----------------------------------------------------------------------------------------------- freeze / eval
def cmd_freeze(args):
    import numpy as np  # noqa: F401
    if FROZEN.exists():
        raise SystemExit(f'{FROZEN} exists; the configuration is frozen once')
    spec = json.loads(Path(args.spec).read_text())
    for k in ('adopted', 'eval_variants', 'basis', 'diagnostics_declared'):
        assert k in spec, k
    doc = dict(frozen_at_kst=now_kst(), frozen_at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
               runner_sha256=tb.sha256(Path(__file__).resolve()),
               validation_data_used_before=False, **spec)
    write_json(FROZEN, doc)
    print(json.dumps(doc, indent=1))


def cmd_eval(args):
    frozen = json.loads(FROZEN.read_text())
    assert frozen['runner_sha256'] == tb.sha256(Path(__file__).resolve()), 'runner changed after freeze'
    assert not (OUT / 'locata-eval').exists(), 'validation data already used'
    rc = receipt('eval', dict(frozen_sha256=tb.sha256(FROZEN)))
    m = Model()
    variants = {k: tuple(v) for k, v in frozen['eval_variants'].items()}
    rows, used = locata_split(m, 'eval', variants)
    m.check_checkpoint_unchanged()
    names = list(variants) + ['trackb_stored']
    doc = dict(receipt=rc, frozen=frozen, recordings=rows, inputs_sha256=used, metrics=locata_metrics('eval', names))
    write_json(OUT / 'locata-eval.json', doc)
    for k, v in doc['metrics'].items():
        if k.endswith('|signed|eval/all'):
            print(k, {x: (round(y, 2) if isinstance(y, float) else y) for x, y in v.items() if x not in ('diagnostic_37way_argmax',)},
                  'diag37', v['diagnostic_37way_argmax'])


# ----------------------------------------------------------------------------------------------- record
def cmd_record(args):
    load = lambda p: json.loads((OUT / p).read_text())
    conclusions = json.loads(Path(args.conclusions).read_text()) if args.conclusions else None
    outputs = {str(rel(p)): tb.sha256(p) for p in sorted(OUT.rglob('*')) if p.is_file()}
    doc = dict(
        title='PhaseCoder output validity (official 6M encoder, CPU): PHASE 4 item 2',
        date='2026-11-30',
        registration=dict(file='PROTOCOL.md', block='Registered 2026-11-30 22:15 KST: PHASE 4 (research-grade finalization)',
                          item=2, commit='45328c10d'),
        status='Research-validity investigation; not a Strict PASS, not Table 1, not a change of the Track B results',
        runner=dict(file='recipes/phasecoder_validity_20261130.py', sha256=tb.sha256(Path(__file__).resolve())),
        scene_helper=dict(file='recipes/phasecoder_validity_scenes.py', sha256=tb.sha256(PKG / 'recipes/phasecoder_validity_scenes.py'),
                          env='.artifacts/env/spatex (pyroomacoustics 0.9.0; never imports the model)'),
        model=dict(export=str(rel(tb.PRISTINE)), commit=tb.COMMIT, checkpoint_copy=str(rel(tb.CKPT)),
                   loader='unmodified checkpoint_utils.load_model / eval_step / utils.get_mag_phase_features / '
                          'phasecoder_model.arbitrary_mic_geometry_embeddings; state digest equal to Track B A/loader-check.json'),
        data_split=dict(configuration=['synthetic scenes (scenes/)', 'official colab demo', 'LOCATA dev Task 1/2 (5 recordings)'],
                        validation='LOCATA eval Task 1/2 (26 recordings), used once after freeze'),
        facts=load('facts.json'), colab=load('colab.json'), synthetic=load('synthetic.json'),
        locata_dev=load('locata-dev.json'),
        frozen_configuration=load('frozen-configuration.json') if FROZEN.exists() else None,
        locata_eval=load('locata-eval.json') if (OUT / 'locata-eval.json').exists() else None,
        conclusions=conclusions, outputs_sha256=outputs,
        commands=[load(p.name) for p in sorted(OUT.glob('command-*.json'))])
    write_json(EVIDENCE, doc)
    print(EVIDENCE, tb.sha256(EVIDENCE))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('subcommand', choices=('facts', 'colab', 'synthetic', 'dev', 'freeze', 'eval', 'record'))
    ap.add_argument('--spec', help='freeze: JSON with adopted, eval_variants, basis, diagnostics_declared')
    ap.add_argument('--conclusions', help='record: JSON with the conclusions')
    args = ap.parse_args()
    ensure_env()
    OUT.mkdir(parents=True, exist_ok=True)
    dict(facts=cmd_facts, colab=cmd_colab, synthetic=cmd_synthetic, dev=cmd_dev, freeze=cmd_freeze, eval=cmd_eval,
         record=cmd_record)[args.subcommand](args)


if __name__ == '__main__':
    main()
