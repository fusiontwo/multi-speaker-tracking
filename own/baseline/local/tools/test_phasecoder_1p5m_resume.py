"""CPU restart regression for the P15 train command. Run with the PhaseCoder training environment."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

# Set these before importing numerical libraries, also in every fresh trainer process.
if __name__ == '__main__':
    os.environ.update(CUDA_VISIBLE_DEVICES='', JAX_PLATFORMS='cpu', OPENBLAS_NUM_THREADS='1')
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'recipes'))

import numpy as np
import phasecoder_1p5m_retrain_20261202 as R


def read(path):
    return json.loads(path.read_text())


def fixture(root):
    import soundfile as sf
    speech = root / 'speech/train-clean-100'
    speech.mkdir(parents=True)
    rng = np.random.default_rng(17)
    for i in range(8):
        sf.write(speech / f'{i}.flac', rng.integers(-30000, 30000, 48, dtype=np.int16), R.FS)
    ring = root / 'ring'
    ring.mkdir()
    for j in range(12):
        room = dict(rirs=rng.normal(size=(2, 8, 3)).astype(np.float16), mics=rng.normal(size=(8, 3)),
                    srcs=rng.normal(size=(2, 3)), rt60=0.2, max_order=1, order_used=1, dims=[3, 4, 5],
                    cut_full=[(3, 3), (3, 3)])
        R.write_shard(ring / f'shard-{j:06d}.npz', [(j, room)])
    np.savez(root / 'esc.npz', audio=rng.integers(-10000, 10000, 96, dtype=np.int16), off=[0, 48, 96], fold=[1, 5])


def worker(root, run, fault, minutes, cutoff):
    import jax
    assert jax.default_backend() == 'cpu'
    R.OUT, R.TRAIN = root / run, root / run / 'train'
    R.RING, R.LIBRI, R.ESC_NPZ = root / 'ring', root / 'speech', root / 'esc.npz'
    R.FRAME, R.LH, R.CTX, R.NFFT = 16, 3, 18, 32
    R.guards = lambda tag: {}  # the full run's disk reservation exceeds this temporary fixture
    R.CFG.update(micro_batch=2, accumulation=2, pool_utterances=2, ring_window=2, val_every=2,
                 warmup=1, stage2_ratio=0.6, peak_lr=0.01, stage2_peak_lr=0.01)
    if not (R.TRAIN / 'plan.json').exists():
        sys.argv = ['trainer', 'train', '--init', '--stage1-steps', '5', '--steps-per-shard', '2']
        R.main()
    # An existing plan owns its batch shape, even if current script defaults differ.
    R.CFG.update(micro_batch=3, accumulation=1)

    state_path = R.TRAIN / 'state.json'
    start = read(state_path)['data_step'] if state_path.exists() else 0
    # Share compiled CPU kernels only. Each worker constructs fresh model, RNG, sampler and optimizer objects.
    jax.config.update('jax_compilation_cache_dir', str(root / 'cpu-cache'))
    jax.config.update('jax_persistent_cache_min_compile_time_secs', 0.1)
    full_mpe = R.mpe_batch
    R.mpe_batch = lambda mics: full_mpe(mics)[:, :, :8]

    def tiny_model(plan):
        hp, graph, params, rest, utils = R.build(dict(transformer_embed_dim=8, transformer_num_heads=1,
            transformer_ff_dim=8, transformer_num_blocks=1, window_size=8, hop_size=4), seed=plan['init_seed'])
        fns = R.make_fns(graph, rest, hp, utils)
        grad = fns['grad_step']
        index = 0

        def traced_grad(params, batch):
            nonlocal index
            step, micro = start + index // plan['accumulation'], index % plan['accumulation']
            digest = R.params_digest(batch)
            loss, grads = grad(params, batch)
            with (R.OUT / 'trace.jsonl').open('a') as f:
                f.write(json.dumps([step, micro, digest, float(loss)]) + '\n')
            if fault == f'micro-{step}-{micro}':
                os._exit(91)
            index += 1
            return loss, grads

        fns['grad_step'] = traced_grad
        return params, fns

    def tiny_validation(fns, esc_val, *, label_empty_context=False, label_rir_support=False):
        win = R.Window()
        win.set([11], wait=False)
        sets = {}
        for name, esc in [('clean', None), ('noisy', esc_val)]:
            if name == 'noisy' and esc is None:
                continue
            b = R.assemble(np.random.default_rng(25), 4, 4, win, [np.arange(48, dtype=np.int16)], esc,
                           label_empty_context=label_empty_context, label_rir_support=label_rir_support)
            sets[name] = {4: dict(wave=fns['wave'](R.to_device(b)), mpe=b['mpe'], lab=b['lab'], truth=b['truth'])}
        return sets, R.params_digest(sets['clean'][4]['wave'])

    R.training_model, R.build_val = tiny_model, tiny_validation
    replace = os.replace

    def crash_at_replace(src, dst):
        name = dst.name
        if dst == state_path:
            doc = read(src)
            name = 'complete' if doc['complete'] else doc['checkpoints'][-1]['tag']
        if fault == 'before-' + name:
            os._exit(91)
        replace(src, dst)
        if fault == 'after-' + name:
            os._exit(91)

    os.replace = crash_at_replace
    sys.argv = ['trainer', 'train', '--minutes', minutes]
    if cutoff:
        sys.argv.extend(['--stage1-cutoff', '2000-01-01T00:00:00+00:00'])
    R.main()


class EvaluationGeometryTest(unittest.TestCase):
    def test_embedding_verification_rejects_nonfinite_reference(self):
        def invalid(mics, embedding_dim):
            return np.full((len(mics), embedding_dim), np.nan)

        model = SimpleNamespace(arbitrary_mic_geometry_embeddings=invalid)
        with self.assertRaisesRegex(ValueError, 'Nonfinite microphone embedding'):
            R.check_mpe(model)

    def test_small_evaluator_centroid_and_translation(self):
        import phasecoder_1p5m_eval_20261202 as evaluation

        model = evaluation.RetrainModel.__new__(evaluation.RetrainModel)
        model.phasecoder_model = R.import_official()[2]
        model.hp = SimpleNamespace(transformer_embed_dim=256)
        xyz = np.array([[0,0,0], [1,0,0], [-1,0,0], [0,1,0], [0,-1,0]]) / 32.
        fixed = model.embeddings(xyz)
        with np.errstate(invalid='ignore'):
            ordinary = model.phasecoder_model.arbitrary_mic_geometry_embeddings(xyz)
        self.assertTrue(np.isfinite(fixed).all())
        np.testing.assert_array_equal(fixed[0], np.zeros(256))
        np.testing.assert_array_equal(fixed[1:], ordinary[1:])
        np.testing.assert_array_equal(fixed, model.embeddings(xyz + [1.5,-2,.5]))


class FreeFieldLabelTest(unittest.TestCase):
    def test_rir_support_matches_discrete_convolution(self):
        # Positive impulses make nonzero convolution an independent exact support oracle.
        with patch.object(R, 'LH', 9), patch.object(R, 'FRAME', 3):
            for tap in range(9):
                for sample in range(11):
                    x = np.zeros(11)
                    x[sample] = 1
                    h = np.zeros((2, 9))
                    h[1, tap] = 1
                    expected = bool(np.convolve(x, h[1])[8:11].any())
                    self.assertEqual(R.target_reaches_frame(x, h), expected, (sample, tap))
            h = np.zeros((2, 9))
            h[0, 0] = h[1, 8] = 1
            x = np.zeros(11)
            x[5] = 1  # In the gap between the windows of a sparse RIR.
            self.assertFalse(R.target_reaches_frame(x, h))
            self.assertFalse(R.target_reaches_frame(x, np.zeros_like(h)))

    def test_no_source_preserves_scene_and_rng(self):
        import phasecoder_1p5m_gates_20261202 as gates

        mics = gates._gate3d_microphones(np.random.default_rng(11), 16, 6)
        pool = [np.zeros(2 * R.FRAME, dtype=np.int16), np.full(2 * R.FRAME, 7, dtype=np.int16)]
        legacy_rng, corrected_rng = (np.random.default_rng(61) for _ in range(2))
        old = gates._gate3d_source_scene(legacy_rng, mics, pool, R.grids())
        new = gates._gate3d_source_scene(corrected_rng, mics, pool, R.grids(), label_empty_context=True)
        self.assertEqual(legacy_rng.bit_generator.state, corrected_rng.bit_generator.state)
        for left, right in zip(old[:3], new[:3], strict=True):
            np.testing.assert_array_equal(left, right)
        silent = ~np.any(new[0], axis=1)
        self.assertTrue(silent.any() and (~silent).any())
        self.assertTrue(np.all(old[3][silent, 0] != R.NO_AZ))
        self.assertTrue(np.all(new[3][silent] == [R.NO_AZ, R.NO_EL, R.NO_DI]))
        self.assertTrue(np.isnan(new[4][silent]).all())
        for left, right in zip(old[3:], new[3:], strict=True):
            np.testing.assert_array_equal(left[~silent], right[~silent])


class RestartTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        fixture(self.root)

    def test_validation_labels_silent_contexts_for_every_array(self):
        bank = self.root / 'ring/shard-000000.npz'
        pool = [np.zeros(48, dtype=np.int16)]
        # The waveform of a zero dry context is zero for either renderer.
        fns = {'wave': lambda batch: batch['spc']}
        with patch.multiple(R, VALBANK=bank, FRAME=16, LH=3, CTX=18), \
                patch.dict(R.CFG, val_per_mics=128), patch.object(R, 'val_pool_files', return_value=[]), \
                patch.object(R, 'load_pool', return_value=pool), patch.object(R, 'to_device', side_effect=lambda b: b):
            old, old_digest = R.build_val(fns, pool)
            new, new_digest = R.build_val(fns, pool, label_empty_context=True)
        self.assertEqual(old_digest, new_digest)
        for split in ('clean', 'noisy'):
            for channels in range(3, 9):
                earlier, fixed = old[split][channels], new[split][channels]
                self.assertTrue(np.any(earlier['lab'][:, 0] != R.NO_AZ))
                self.assertTrue(np.all(fixed['lab'] == [R.NO_AZ, R.NO_EL, R.NO_DI]))
                self.assertTrue(np.isnan(fixed['truth']).all())
                np.testing.assert_array_equal(earlier['mpe'], fixed['mpe'])

    def launch(self, run, code, fault='', minutes=55, cutoff=False):
        cmd = [sys.executable, '-I', '-B', __file__, 'worker', str(self.root), run, fault, str(minutes), str(int(cutoff))]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        self.assertEqual(result.returncode, code, result.stdout + result.stderr)
        return read(self.root / run / 'train/state.json')

    def latest(self, run, tag):
        folder = self.root / run / 'train'
        state = read(folder / 'state.json')
        ckpt = state['checkpoints'][-1]
        self.assertEqual(tag, ckpt['tag'])
        for k in ('params', 'opt'):
            with np.load(folder / ckpt[k]) as z:
                for key in z.files:
                    z[key]  # force CRC verification of every member
        return state

    def test_interrupted_training(self):
        self.launch('reference', 0)
        ref = self.launch('reference', 10)
        split = self.launch('resume', 0, minutes=0)
        self.assertEqual(split['data_step'], 1)
        self.assertTrue(split['checkpoints'][-1]['recovery_only'])
        # Kill before both payload renames, before the manifest switch and immediately after it.
        for fault, tag in [('before-params-s1-000002.npz', 's1-000001'), ('before-opt-s1-000002.npz', 's1-000001'),
                           ('before-s1-000002', 's1-000001'), ('after-s1-000002', 's1-000002')]:
            self.launch('resume', 91, fault)
            self.latest('resume', tag)
            self.assertEqual(read(self.root / 'resume/train/progress.json')['checkpoint_data_step'], 1)
        # Lose one full uncheckpointed update plus part of its successor with the producer prefetching.
        self.launch('resume', 91, 'micro-3-0')
        self.latest('resume', 's1-000002')
        self.launch('resume', 91, 'before-s2-000000')
        self.latest('resume', 's1-000005')
        self.launch('resume', 0)
        self.launch('resume', 91, 'after-s2-000003')
        self.latest('resume', 's2-000003')
        self.launch('resume', 91, 'after-complete')
        final = self.launch('resume', 10)
        self.assertTrue(read(self.root / 'resume/train/progress.json')['complete'])
        for key in ('data_step', 'step_in_stage', 'stage', 'stage1_selected', 'final', 'sampler'):
            self.assertEqual(final[key], ref[key], key)
        self.assertEqual(final['data_step'], 8)
        keys = ('tag', 'params_digest', 'opt_digest', 'val')
        self.assertEqual([tuple(c[k] for k in keys) for c in ref['checkpoints']],
                         [tuple(c[k] for k in keys) for c in final['checkpoints'] if not c['recovery_only']])
        self.assertNotEqual(ref['checkpoints'][0]['params_digest'], ref['checkpoints'][-1]['params_digest'])
        ref_dir, split_dir = (self.root / run / 'train' for run in ('reference', 'resume'))
        for k in ('params', 'opt'):
            name = final['checkpoints'][-1][k]
            with np.load(ref_dir / name) as a, np.load(split_dir / name) as b:
                self.assertEqual(a.files, b.files)
                for key in a.files:
                    self.assertEqual(a[key].dtype, b[key].dtype)
                    self.assertEqual(a[key].shape, b[key].shape)
                    self.assertEqual(a[key].tobytes(), b[key].tobytes(), key)
        self.assertEqual({p.name for p in split_dir.glob('opt-*.npz')}, {c['opt'] for c in final['checkpoints']})

        def trace(run):
            return [json.loads(line) for line in (self.root / run / 'trace.jsonl').read_text().splitlines()]
        expected = {tuple(row[:2]): row[2:] for row in trace('reference')}
        self.assertEqual(len(expected), 16)
        actual = trace('resume')
        self.assertGreater(len(actual), 16)
        self.assertEqual({tuple(row[:2]) for row in actual}, expected.keys())
        for step, micro, digest, loss in actual:
            self.assertEqual([digest, loss], expected[step, micro])
        print(json.dumps(dict(data_steps=8, microbatches=16, resumed_microbatch_visits=len(actual),
                              final_params_sha256=ref['checkpoints'][-1]['params_digest'],
                              final_opt_npz_sha256=hashlib.sha256((ref_dir / ref['checkpoints'][-1]['opt']).read_bytes()).hexdigest(),
                              largest_checkpoint_bytes=max(p.stat().st_size for p in split_dir.glob('*.npz')))))

    def test_cutoff_commit(self):
        # A terminal checkpoint is authoritative even when its plan mirror is still old.
        state = self.launch('cutoff', 91, 'after-s1-000001', cutoff=True)
        folder = self.root / 'cutoff/train'
        self.assertEqual(state['stage1_cutoff_applied']['at_step'], 1)
        self.assertEqual(read(folder / 'plan.json')['stage2_steps'], 3)
        self.launch('cutoff', 0)
        self.assertEqual(read(folder / 'plan.json')['stage2_steps'], 1)
        final = self.launch('cutoff', 10)
        self.assertEqual((final['data_step'], final['final']), (2, 's2-000001'))

    def test_selected_clean_checkpoint_retains_moments(self):
        state = self.launch('selected', 91, 'after-s1-000005')
        folder = self.root / 'selected/train'
        # Exercise a nonterminal validation winner, irrespective of the tiny fixture's scores.
        winner = next(c for c in state['checkpoints'] if c['tag']=='s1-000002')
        winner['val']['clean']['loss'] = -1
        R.write_json(folder/'state.json', state)
        state = self.launch('selected', 0)
        handoff = state['checkpoints'][-1]
        self.assertEqual(state['stage1_selected'],winner['tag'])
        self.assertEqual(handoff['tag'],'s2-000000')
        for field in ('params_digest','opt_digest'):
            self.assertEqual(handoff[field],winner[field])
        with np.load(folder/winner['opt']) as a, np.load(folder/handoff['opt']) as b:
            self.assertEqual(a.files,b.files)
            for key in a.files:
                np.testing.assert_array_equal(a[key],b[key])
        print(json.dumps(dict(selected_clean=winner['tag'], transition=handoff['tag'],
            optimizer_sha256=handoff['opt_digest'], parameters_sha256=handoff['params_digest'])))

    def test_legacy_sampler(self):
        state = self.launch('legacy', 0, minutes=0)
        folder = self.root / 'legacy/train'
        del state['sampler']
        for ckpt in state['checkpoints']:
            del ckpt['opt_digest'], ckpt['recovery_only']
        R.write_json(folder / 'state.json', state)
        # A pre-fix run may already have lost the optimizer before its manifest switch.
        opt = folder / state['checkpoints'][-1]['opt']
        saved = opt.read_bytes()
        opt.unlink()
        with patch.object(R, 'TRAIN', folder), self.assertRaisesRegex(FileNotFoundError, 'missing committed opt'):
            R.cmd_train(SimpleNamespace(init=False))
        opt.write_bytes(saved)
        resumed = self.launch('legacy', 0, minutes=0)
        self.assertEqual(resumed['sampler'], dict(seed=R.SEED_TRAIN, first_step=1, first_pool=1, steps_per_pool=2))
        # Compute the next two batches independently with the old segment's pool, draw order and RIR window.
        with patch.multiple(R, RING=self.root / 'ring', LIBRI=self.root / 'speech', FRAME=16, LH=3, CTX=18):
            win = R.Window()
            win.set([0, 1], wait=False)
            pool = R.load_pool(R.train_pool_files(1, 2))
            rng = np.random.default_rng([R.SEED_TRAIN, 1, 1])
            rows = (folder.parent / 'trace.jsonl').read_text().splitlines()[-2:]
            for row in rows:
                batch = R.assemble(rng, int(rng.integers(3, 9)), 2, win, pool)
                batch['mpe'] = batch['mpe'][:, :, :8]
                digest = R.params_digest({k: v for k, v in batch.items() if k not in ('truth', 'mics')})
                self.assertEqual(digest, json.loads(row)[2])

    def test_ring_restart(self):
        training = self.root / 'train'
        training.mkdir()
        ring = self.root / 'ring'
        (ring / 'shard-000000.npz').unlink()  # expired prefix
        (ring / 'shard-000005.npz').unlink()  # gap in the committed window
        (ring / 'shard-000005.npz.tmp.npz').write_bytes(b'partial')
        stats = self.root / 'ring-shards.jsonl'
        stats.write_text('{"shard":0}\n{"shar')
        R.write_json(training / 'progress.json', dict(checkpoint_data_step=8, data_step=12))
        R.write_json(training / 'plan.json', dict(steps_per_shard=2, ring_window=2))
        with patch.multiple(R, OUT=self.root, TRAIN=training, RING=ring, ROOMS_PER_SHARD=1), \
                patch.object(R, 'guards', return_value={}), patch.object(R, 'mem_available_kb', return_value=2**25), \
                patch('multiprocessing.get_context') as context:
            generate = context.return_value.Pool.return_value.__enter__.return_value.imap_unordered
            generate.side_effect = InterruptedError('captured requested rooms')
            with self.assertRaises(InterruptedError):
                R.cmd_rirgen(SimpleNamespace(workers=1, ahead=1))
            generate.assert_called_once_with(R._room_job, [(R.SEED_TRAIN, 5)])
        self.assertTrue((ring / 'shard-000004.npz').is_file())
        self.assertEqual([json.loads(line)['shard'] for line in stats.read_text().splitlines()],
                         [0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 11])


if __name__ == '__main__':
    if sys.argv[1:2] == ['worker']:
        root, run, fault, minutes, cutoff = sys.argv[2:]
        worker(Path(root), run, fault, minutes, bool(int(cutoff)))
    else:
        unittest.main()
