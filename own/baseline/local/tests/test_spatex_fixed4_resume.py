"""Run with the pinned SPATEX training interpreter, e.g. python -IB tests/test_spatex_fixed4_resume.py."""
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parents[1]
OVERLAY = HERE / 'tools/spatex_fixed4_compat'
UPSTREAM = Path(os.environ.get('SPATEX_OFFICIAL_ROOT', HERE / '.artifacts/src/spatex')).resolve()


def worker(folder, start, fault):
    import numpy as np
    import torch
    sys.path[:0] = [str(OVERLAY), str(UPSTREAM)]
    import train_overlay
    from src.training import network_TACDeFTAN2 as network

    # Exercise real worker prefetch and a nonempty dynamic scaler on the CPU.
    # The official trainer normally enables both only on CUDA.
    loader = torch.utils.data.DataLoader

    def cpu_loader(*args, **kwargs):
        return loader(*args, **kwargs, num_workers=2)

    def cpu_scaler(**kwargs):
        return torch.amp.GradScaler('cpu', **dict(kwargs, enabled=True))

    torch.utils.data.DataLoader = cpu_loader
    torch.cuda.amp.GradScaler = cpu_scaler

    # Make Python/NumPy RNG observable in addition to the official torch dropout.
    # Inject one overflow in the first group of epoch 1 before the interruption.
    forward = network.Net.forward
    train_calls = 0

    def traced(self, mixed, *args, **kwargs):
        nonlocal train_calls
        assert mixed.device.type == 'cpu'
        output, loss = forward(self, mixed, *args, **kwargs)
        factor = (1 + random.random() + np.random.random()) / 3
        loss = loss * factor
        if self.training:
            train_calls += 1
            if start == 0 and train_calls == 8:
                loss.register_hook(lambda g: torch.full_like(g, float('inf')))
            if fault == 'backward' and train_calls == 2:
                loss.register_hook(lambda _: os._exit(91))
        digest = hashlib.sha256(mixed.contiguous().numpy().tobytes()).hexdigest()
        with (folder / 'trace').open('a') as log:
            print(json.dumps([self.training, digest, factor, loss.item()]), file=log)
        if fault == 'validation' and not self.training:
            os._exit(91)
        return output, loss

    network.Net.forward = traced

    replace = os.replace

    def crash_before_publish(src, dst):
        if fault == 'replace' and Path(dst).name == 'mid-epoch.pt':
            state = torch.load(src, map_location='cpu', weights_only=True)
            if (state['epoch'], state['next_batch']) == (1, 7):
                os._exit(91)
        replace(src, dst)

    os.replace = crash_before_publish
    sys.argv = ['train_overlay.py', str(folder), '--start_epoch', str(start),
                '--n_train_items', '6', '--n_test_items', '2']
    train_overlay.main()


class ResumeTest(unittest.TestCase):
    def test_full_recipe_config(self):
        sys.path.insert(0, str(OVERLAY))
        from full_config import prepare
        release = UPSTREAM/'configs/spatex_fixed4.json'
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)/'run'
            libri = Path(tmp)/'speech'
            path = directory/'config.json'
            prepare(release, directory, libri)
            expected = json.loads(path.read_bytes())
            self.assertEqual(expected['single_device_ddp_ranks'], 8)
            self.assertEqual(expected['gradient_accumulation_steps'], 8)
            self.assertEqual(expected['batch_size'], 8)
            for split in ('train_data', 'val_data', 'test_data'):
                self.assertEqual(expected[split]['input_dir'], str(libri))
            legacy = expected.copy()
            del legacy['single_device_ddp_ranks']
            path.write_text(json.dumps(legacy))
            prepare(release, directory, libri)
            self.assertEqual(json.loads(path.read_bytes()), expected)
            checkpoint = directory/'mid-epoch.pt'
            checkpoint.write_bytes(b'saved state')
            previous_time = path.stat().st_mtime_ns
            prepare(release, directory, libri)
            self.assertEqual(path.stat().st_mtime_ns, previous_time)
            path.write_text(json.dumps(legacy))
            with self.assertRaisesRegex(ValueError, 'training state'):
                prepare(release, directory, libri)
            self.assertEqual(json.loads(path.read_bytes()), legacy)
            self.assertEqual(checkpoint.read_bytes(), b'saved state')
            checkpoint.unlink()
            legacy['optim']['lr'] = 1.0
            path.write_text(json.dumps(legacy))
            with self.assertRaisesRegex(ValueError, 'release settings'):
                prepare(release, directory, libri)
            self.assertEqual(json.loads(path.read_bytes()), legacy)

    def test_cpu_interrupted_equivalence(self):
        import numpy as np
        import soundfile as sf
        import torch

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            speech = root / 'speech'
            rng = np.random.default_rng(412)
            config = json.loads((UPSTREAM / 'configs/spatex_fixed4.json').read_text())
            for key, count in [('train_data', 15), ('val_data', 5)]:
                data = config[key]
                data.update(input_dir=str(speech), num_samples=count, segment_len=0.064, enrollment_len=0.064,
                            rt60_range=[0.15, 0.16])
                for speaker in range(3):
                    chapter = speech / data['subsets'][0] / str(speaker) / '1'
                    chapter.mkdir(parents=True)
                    for utterance in range(2):
                        sf.write(chapter / f'{utterance}.wav', rng.normal(0, 0.1, 800), 8000)
            config['model_params'].update(win=32, n_layers=1, emb_dim=8, att_dim=8, hidden_dim=16, n_head=2,
                                          emb_ks=2, emb_hs=1, spk_emb_dim=8, tac_hidden_dim=8)
            config.update(epochs=1, fix_lr_epochs=0, gradient_accumulation_steps=2, batch_size=4,
                          eval_batch_size=2, amp_init_scale=8, amp_growth_interval=2)
            config['lr_sched'].update(patience=0, threshold=1e5)
            reference, split = root / 'reference', root / 'split'
            for folder in (reference, split):
                folder.mkdir()
                (folder / 'config.json').write_text(json.dumps(config))

            def launch(folder, start=0, fault='', segment=False):
                env = dict(os.environ, CUDA_VISIBLE_DEVICES='', SPATEX_OFFICIAL_ROOT=str(UPSTREAM),
                           SPATEX_CHECKPOINT_EVERY_STEPS='0' if folder == reference else '2',
                           SPATEX_SEGMENT_EPOCHS=str(int(segment)), SPATEX_CKPT_BLOCKS='1', SPATEX_MEM_FRACTION='',
                           OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', PRA_NUM_THREADS='1',
                           TORIO_USE_FFMPEG_VERSION='5', MPLCONFIGDIR=str(root / 'matplotlib'))
                result = subprocess.run([sys.executable, '-IB', __file__, 'worker', str(folder), str(start), fault],
                                        cwd=UPSTREAM, env=env, capture_output=True, text=True, timeout=120)
                self.assertEqual(result.returncode, 91 if fault else 0, result.stdout + result.stderr)

            def read(path):
                return torch.load(path, map_location='cpu', weights_only=True)

            def trace(folder):
                return [json.loads(s) for s in (folder / 'trace').read_text().splitlines()]

            launch(reference)
            launch(split, fault='replace')
            sidecar = split / 'mid-epoch.pt'
            state = read(sidecar)
            self.assertEqual((state['epoch'], state['next_batch'], state['pending_microbatches']), (1, 4, 0))
            self.assertEqual((state['metric_count'], state['skipped']), (4, 1))
            self.assertEqual(sorted(state['order']), list(range(15)))
            self.assertFalse((split / '1.pt').exists())

            first_restart = len(trace(split))
            committed = hashlib.sha256(sidecar.read_bytes()).digest()
            launch(split, start=1, fault='backward')
            self.assertEqual(hashlib.sha256(sidecar.read_bytes()).digest(), committed)
            second_restart = len(trace(split))
            launch(split, start=1, fault='validation')
            end = read(sidecar)
            self.assertEqual((end['next_batch'], end['metric_count'], end['skipped']), (7, 7, 1))
            self.assertNotEqual(state['scaler'], end['scaler'])
            self.assertFalse((split / '1.pt').exists())
            val_restart = len(trace(split))
            launch(split, start=1, segment=True)
            self.assertFalse(sidecar.exists())
            self.assertFalse((split / '.mid-epoch.tmp').exists())

            expected, actual = trace(reference), trace(split)
            self.assertEqual([row[0] for row in expected], ([True] * 7 + [False] * 2) * 2)
            epoch_one = expected[9:]
            self.assertEqual(actual[:first_restart], expected[:9] + epoch_one[:7])
            self.assertEqual(actual[first_restart:second_restart], epoch_one[4:6])
            self.assertEqual(actual[second_restart:val_restart], epoch_one[4:8])
            self.assertEqual(actual[val_restart:], epoch_one[7:])  # only validation is replayed

            def exact(a, b):
                if torch.is_tensor(a):
                    torch.testing.assert_close(a, b, rtol=0, atol=0)
                elif isinstance(a, dict):
                    self.assertEqual(a.keys(), b.keys())
                    for k in a:
                        exact(a[k], b[k])
                elif isinstance(a, (tuple, list)):
                    self.assertEqual(len(a), len(b))
                    for x, y in zip(a, b):
                        exact(x, y)
                else:
                    self.assertEqual(a, b)

            for epoch in range(2):
                a, b = (read(folder / f'{epoch}.pt') for folder in (reference, split))
                exact(a, b)  # every model tensor, Adam moment, scheduler, scaler and both metric histories
                self.assertEqual(b['train_metrics']['loss'][epoch],
                                 sum(row[-1] for row in expected[epoch * 9:epoch * 9 + 7]) / 7)
            self.assertLess(b['optim_state_dict']['param_groups'][0]['lr'], config['optim']['lr'])
            self.assertEqual((split / 'results.csv').read_bytes(), (reference / 'results.csv').read_bytes())


if __name__ == '__main__':
    if sys.argv[1:2] == ['worker']:
        worker(Path(sys.argv[2]), int(sys.argv[3]), sys.argv[4])
    else:
        unittest.main()
