"""Gate 4 order, interrupted receipts and native evaluation routing; uses archived data only."""
import ast
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / 'audit/completion-20261203/spatex/single/continuation'
sys.path.insert(0, str(ROOT / 'tools/spatex_fixed4_compat'))
import gate4_resume as gate
sys.path.insert(0, str(HERE))
import native_gate


def pure_shuffle(seed, size, base_seed_draws):
    # ATen CPU MT19937 -> small-n Fisher–Yates. Independent of DataLoader and torch.
    s = [seed & 0xffffffff]
    for i in range(1, 624):
        x = s[-1]
        s.append((1812433253 * (x ^ (x >> 30)) + i) & 0xffffffff)
    def draws():
        while True:
            for i in range(624):
                y = (s[i] & 0x80000000) | (s[(i+1) % 624] & 0x7fffffff)
                s[i] = s[(i+397) % 624] ^ (y >> 1) ^ ((y & 1) * 0x9908b0df)
            for x in s:
                x ^= x >> 11
                x ^= (x << 7) & 0x9d2c5680
                x ^= (x << 15) & 0xefc60000
                yield x ^ (x >> 18)
    g = draws()
    for _ in range(base_seed_draws):
        next(g)
    ids = list(range(size))
    for i in range(size-1):
        j = i + next(g) % (size-i)
        ids[i], ids[j] = ids[j], ids[i]
    return ids


def native_seed():
    m = (1 << 63) - 1
    a, b = 6364136223846793005, 1442695040888963407
    return ((230*a + 2*b) % m)*a % m


class GateTests(unittest.TestCase):
    def test_native_admission_provenance_and_thresholds(self):
        fresh_path = HERE.parent/'fresh-inputs.json'
        roster = native_gate.read(fresh_path)['rows']
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            config = directory/'config.json'
            config.write_text('{}')
            def arm(name, hits):
                folder = directory/name
                folder.mkdir(exist_ok=True)
                binding = dict(arm=name, config=native_gate.sha(config), inputs=native_gate.sha(fresh_path),
                               script=native_gate.sha(HERE/'cuda_native.py'), design=native_gate.sha(HERE/'cuda-registration.md'))
                if name == 'release':
                    binding['weights'] = native_gate.RELEASE
                else:
                    binding.update(initial=native_gate.PARENT, sampler=list(range(512)))
                    state = folder/'resume.pt'
                    state.write_bytes(b'synthetic fixture for '+name.encode())
                    updates = [dict(ids=list(range(i,i+8)),updated=1) for i in range(0,512,8)]
                    gate.write_json(folder/'progress.json',dict(binding=binding, updates=updates, next_sample=512,
                                                                global_step=814, optimizer_updates=64))
                    binding.update(endpoint=native_gate.sha(state))
                groups = {}
                for split in ('historical','validation','fresh'):
                    rows=[]
                    for i,r in enumerate(roster):
                        q = int(r['power'][1] < r['power'][0])
                        chosen=[0,1,0,0] if i<hits else [2,2,0,0]
                        rows.append(dict(scene=i,level=0,chosen=chosen,quiet_target=q,joint=i<hits,quiet_correct=i<hits,
                                         si_snr=[[float(a==j) for j in range(3)] for a in chosen],
                                         wave_sha256=['0'*64]*4))
                    groups[split]=dict(joint=hits,quiet=hits,n=16)
                    gate.write_json(folder/(split+'.json'),dict(binding=binding, rows=rows, joint=hits, quiet=hits))
                gate.write_json(folder/'done.json',dict(binding=binding, panels=groups))
            arm('release',15)
            arm('original',11)
            arm('radial',12)
            self.assertEqual(native_gate.assess(directory,config)['selected_arm'],'radial')
            arm('original',12)
            self.assertEqual(native_gate.assess(directory,config)['selected_arm'],'original')
            path=directory/'radial/progress.json'
            progress=native_gate.read(path)
            progress['updates'][-1]['updated']=0
            progress['optimizer_updates']-=1
            progress['global_step']-=1
            gate.write_json(path,progress)
            unequal=native_gate.assess(directory,config)
            self.assertIsNone(unequal['selected_arm'])
            self.assertTrue(unequal['decision'].startswith('INCONCLUSIVE'))
            arm('radial',12)
            arm('release',11)
            self.assertIsNone(native_gate.assess(directory,config)['selected_arm'])
            (directory/'radial/resume.pt').write_bytes(b'corrupted')
            with self.assertRaises(AssertionError):
                native_gate.assess(directory,config)

    def test_archived_native_permutation(self):
        path = ROOT / '.artifacts/outputs/spatex-fixed4-single-radial-20261203/bounded-epoch-2/population.json'
        expected = [r['uid'] for r in json.loads(path.read_bytes())['rows']]
        self.assertEqual(len(expected), 64)
        old = pure_shuffle(native_seed(), 10000, 0)[:64]
        official = pure_shuffle(native_seed(), 10000, 2)[:64]
        self.assertEqual(expected, official)
        self.assertEqual(sum(a == b for a,b in zip(expected, old)), 0)
        if os.environ.get('SPATEX_TEST_NATIVE_LOADER') == '1':
            import torch
            actual = gate.shuffled_order(torch, 10000, native_seed(), 1200)
            self.assertEqual(actual, pure_shuffle(native_seed(), 10000, 2)[:1200])

    def test_native_validation_inputs(self):
        path = ROOT / 'audit/spatex-full-pair-training/direction/corrected/local.py'
        spec = importlib.util.spec_from_file_location('spatex_gate4_local', path)
        local = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(local)
        tree = ast.parse((HERE/'cuda_native.py').read_bytes())
        fn = next(v for v in tree.body if getattr(v, 'name', '')=='evaluation')
        expr = ast.Expression(fn.body[0].value)
        record = eval(compile(expr, '<native-evaluation-manifest>', 'eval'), {'c':local})
        for split in ('gate','validation'):
            rows = record['sets'][split]['rows']
            self.assertEqual([r['i'] for r in rows],list(range(16)))
            self.assertTrue(all(len(r['sha256'])==64 for r in rows))

    def test_native_overflow_allowance_survives_restore(self):
        updates = [751, 751, 752, 752]
        self.assertEqual(gate.recorded_skips(updates, 750), 2)
        self.assertEqual(gate.recorded_skips(updates + [752, 752], 750), 4)
        with self.assertRaises(ValueError):
            gate.recorded_skips([752], 750)
        fn = ast.parse((HERE/'cuda_native.py').read_bytes())
        call = next(n for n in ast.walk(fn) if isinstance(n, ast.Call)
                    and getattr(n.func,'attr','')=='train_epoch_accumulated')
        self.assertIn('max_nonfinite_gradient_skips_per_epoch',{k.arg for k in call.keywords})

    def test_interrupted_manifest(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'validation.json'
            rows = [{'ids':list(range(8))}]
            gate.write_json(path, rows)
            with self.assertRaises(RuntimeError):
                with gate.atomic(path) as stream:
                    stream.write(b'incomplete validation')
                    raise RuntimeError('interrupted before commit')
            self.assertEqual(gate.completed_validation(json.loads(path.read_bytes()), 17, 8), 8)
            rows.extend([{'ids':list(range(8,16))},{'ids':[16]}])
            gate.write_json(path, rows)
            self.assertEqual(gate.completed_validation(json.loads(path.read_bytes()),17,8),17)
            self.assertEqual(gate.validation_digest(rows),gate.validation_digest(json.loads(path.read_bytes())))
            self.assertNotEqual(gate.validation_digest(rows),gate.validation_digest(rows[:-1]))
            for invalid in [rows[1:], rows + [rows[-1]], [rows[0],rows[0]], [{'ids':[0,1]}]]:
                with self.assertRaises(ValueError):
                    gate.completed_validation(invalid,17,8)


if __name__=='__main__':
    unittest.main()
