"""Evaluation of the INDEPENDENT RETRAIN (reduced scale) PhaseCoder-1.5M model (stream P15) through the unchanged
paper-faithful pipeline of the 6M encoder (PROTOCOL.md registration 2026-12-02 01:59, items 2-12; runner
recipes/phasecoder_paperfaithful_20261202.py, reused read-only). Never the authors' 1.5M checkpoint.

Only two things differ from the 6M runs, both by substitution at run time (the 6M runner file is not edited):
  - the model object: pv.Model -> RetrainModel (official PRISTINE model code with the paper's Small configuration and the
    weights of the checkpoint selected by the registered rule; official get_mag_phase_features and eval_step);
  - the output folder: .artifacts/outputs/phasecoder-1p5m-retrain-20261202/eval/ (the 6M outputs are never touched).
Labels A / B keep their meaning (A = env/phasecoder, B = env/phasecoder-independent; CPU).

Subcommands (CUDA_VISIBLE_DEVICES= JAX_PLATFORMS=cpu, <env>/bin/python -I -B):
  infer-locata --label A|B, infer-rsl --label A|B, score    as in the 6M runner
"""
import json
import os
from pathlib import Path
import resource
import sys
import time

sys.dont_write_bytecode = True
PKG = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PKG / 'recipes'))
import phasecoder_paperfaithful_20261202 as pf          # noqa: E402  read-only reuse
import phasecoder_validity_20261130 as pv               # noqa: E402
import phasecoder_trackb_20261130 as tb                 # noqa: E402
import phasecoder_1p5m_retrain_20261202 as R            # noqa: E402

EVAL = R.OUT / 'eval'
PF_RUNNER_SHA = '9e08425e64e414c946fb542c8faad4d34c775fe5e5b685b456ccbb812724c777'   # 6M runner as recorded 05:05


def selected_checkpoint():
    """Registered rule: the final checkpoint named by train/state.json ('final'), i.e. the last Stage-2 checkpoint, or
    the best-validation Stage-1 checkpoint if Stage 2 did not run. Fixed before any real-data result."""
    st = json.loads((R.TRAIN / 'state.json').read_text())
    assert st.get('complete'), 'training not complete'
    ck = [c for c in st['checkpoints'] if c['tag'] == st['final']][-1]
    return R.TRAIN / ck['params'], ck


class RetrainModel:
    """Same interface as pv.Model (embeddings, run, state_digest, check_checkpoint_unchanged)."""

    def __init__(self):
        import jax
        import numpy as np
        self.ckpt, self.meta = selected_checkpoint()
        self.ckpt_sha = tb.sha256(self.ckpt)
        assert jax.default_backend() == 'cpu' and all(d.platform == 'cpu' for d in jax.devices())
        self.checkpoint_utils, model_hparams, self.phasecoder_model, self.utils = R.import_official()
        self.model, self.hp, self.state_digest = R.load_trained_model(self.ckpt)
        assert self.state_digest == self.meta['params_digest']
        self.np = np
        self.jnp = jax.numpy
        self.compute_s = 0.0
        self.frames = 0

    def check_checkpoint_unchanged(self):
        assert tb.sha256(self.ckpt) == self.ckpt_sha, 'checkpoint changed'
        return True

    def embeddings(self, coords):
        return self.phasecoder_model.arbitrary_mic_geometry_embeddings(self.np.asarray(coords, dtype=self.np.float64),
                                                                       embedding_dim=self.hp.transformer_embed_dim)

    def run(self, x, emb, batch=32):
        np = self.np
        out = []
        t0 = time.time()
        for i in range(0, len(x), batch):
            if i % (batch * 16) == 0:
                pv.mem_guard()
            xb = np.asarray(x[i:i + batch], dtype=np.float32)
            n = len(xb)
            if n < batch:
                xb = np.concatenate([xb, np.zeros((batch - n,) + xb.shape[1:], np.float32)])
            feats = self.utils.get_mag_phase_features(self.jnp.array(xb), hparams=self.hp)
            az = self.checkpoint_utils.eval_step(self.model, feats, emb)[0]
            out.append(np.asarray(az)[:n])
        self.compute_s += time.time() - t0
        self.frames += len(x)
        return np.concatenate(out).astype(np.float32) if out else np.zeros((0, 38), np.float32)


def main():
    assert tb.sha256(Path(pf.__file__).resolve()) == PF_RUNNER_SHA, '6M paper-faithful runner changed'
    pf.OUT = EVAL
    _instances = []

    def factory():
        m = RetrainModel()
        _instances.append(m)
        return m
    pv.Model = factory
    sys.argv[0] = 'recipes/phasecoder_paperfaithful_20261202.py (via recipes/phasecoder_1p5m_eval_20261202.py)'
    t0 = time.time()
    try:
        pf.main()
    finally:
        if _instances:
            m = _instances[0]
            cmd = sys.argv[1] if len(sys.argv) > 1 else '?'
            label = sys.argv[sys.argv.index('--label') + 1] if '--label' in sys.argv else '-'
            pv.write_json(EVAL / f'cost-{cmd}-{label}.json', dict(
                checkpoint=str(m.ckpt), checkpoint_sha256=m.ckpt_sha, checkpoint_meta=m.meta, params_digest=m.state_digest,
                frames=m.frames, audio_seconds=m.frames * 0.25, model_compute_seconds=round(m.compute_s, 2),
                rtf_model_compute=(m.compute_s / (m.frames * 0.25)) if m.frames else None,
                wall_seconds=round(time.time() - t0, 1), peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024,
                cpu_affinity=sorted(os.sched_getaffinity(0)), threads=os.environ.get('OMP_NUM_THREADS'), kst=R.now_kst(),
                note='RTF = model compute (features + forward, 250 ms frames, batch 32/64, CPU) / audio duration; wall time '
                     'includes archive decompression, resampling, WebRTC VAD and both input conditions.'))


if __name__ == '__main__':
    main()
