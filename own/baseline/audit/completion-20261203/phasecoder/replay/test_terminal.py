"""Exercise the real terminal commit logic with disposable data and injected interruption."""
import ast
import copy
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path[:0] = [str(HERE), str(ROOT/'recipes')]
import phasecoder_1p5m_retrain_20261202 as release
import recovery


class TerminalTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(dir='/dev/shm')
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        attempt = self.root/'attempt-test'
        attempt.mkdir()
        self.folder = attempt/'step-915'
        self.folder.mkdir()
        self.event = dict(step=915, exact_native_model_and_adam_replay=True, direction_class=23,
                          files={'class-indices.npz': ''})
        raw = self.folder/'class-indices.npz'
        raw.write_bytes(b'controlled witness payload')
        self.event['files'][raw.name] = recovery.file_hash(raw)
        release.write_json(self.folder/'event.json', self.event)
        self.events = {key:'attempt-test/step-915' for key in ('first_constant','first_plus50')}
        self.binding = dict(recipe='disposable-recipe')
        self.history = [dict(step=k) for k in range(0,16001,1000)]
        stream = SimpleNamespace(bit_generator=SimpleNamespace(state={'state':123}))
        # Production JSON writer and verification code. JAX next-update equivalence has its own test.
        codec = SimpleNamespace(tree_save=lambda p,v:p.write_bytes(repr(v).encode()), write_json=release.write_json)
        recovery.save(self.root,attempt,codec,self.binding,16000,1,2,stream,stream,self.history,self.events)

    def publish(self):
        recovery.publish_terminal(self.root, release, self.binding)

    def test_restart_between_publications(self):
        class Interrupted:
            def write_json(_, path, value):
                if path.name == 'complete.json':
                    raise InterruptedError()
                release.write_json(path,value)
        with self.assertRaises(InterruptedError):
            recovery.publish_terminal(self.root, Interrupted(), self.binding)
        self.assertFalse((self.root/'complete.json').exists())
        release.write_json(self.root/'first-events.json', {'outdated':True})
        self.publish()
        before = (self.root/'complete.json').read_bytes()
        self.publish()
        self.assertEqual(before,(self.root/'complete.json').read_bytes())
        self.assertEqual(json.loads(before)['cursor_sha256'],recovery.file_hash(self.root/'cursor.json'))
        self.assertEqual(json.loads((self.root/'first-events.json').read_bytes()),self.events)

    def test_metadata_changed(self):
        release.write_json(self.folder/'event.json', dict(self.event, azimuth_deg=-70))
        with self.assertRaises(ValueError):
            self.publish()

    def test_state_changed(self):
        (self.folder.parent/'resume-16000.npz').write_bytes(b'truncated')
        with self.assertRaises(AssertionError):
            self.publish()

    def test_event_payload_changed(self):
        (self.folder/'class-indices.npz').write_bytes(b'changed')
        with self.assertRaises(ValueError):
            self.publish()

    def test_partial_validation(self):
        p = self.root/'cursor.json'
        c = json.loads(p.read_bytes())
        del c['history'][1]
        release.write_json(p,c)
        with self.assertRaises(AssertionError):
            self.publish()

    def test_driver_terminal_order(self):
        # Execute the same source transformation the real launcher applies, then inspect the actual loop.
        src = (HERE/'run.py').read_text()
        driver = ast.parse(src)
        original = ROOT/'recipes/phasecoder_1p5m_gates_20261202.py'
        ns = {'orig':original}
        prepare = src[src.index('s=orig.read_text()'):src.index('arm=baseline["config"]')]
        exec(prepare,ns)
        model = ast.parse(ns['s'])
        by_name = {node.name:node for node in ast.walk(model) if isinstance(node,ast.FunctionDef)}
        replay_loop, = [node for node in ast.walk(by_name['cmd_gate3d']) if isinstance(node,ast.For)
                        and isinstance(node.target,ast.Name) and node.target.id=='k']
        calls = {node.func.id:node.lineno for node in ast.walk(replay_loop)
                 if isinstance(node,ast.Call) and isinstance(node.func,ast.Name)}
        self.assertLess(calls['replay_compare'],calls['replay_save'])
        self.assertLess(calls['replay_save'],calls['step'])
        self.assertLess(next(n.lineno for n in ast.walk(replay_loop) if isinstance(n,ast.Call)
                      and isinstance(n.func,ast.Attribute) and ast.unparse(n.func)=='hist.append'),calls['replay_save'])
        save, = [n for n in driver.body if isinstance(n,ast.FunctionDef) and n.name=='save']
        recorded = []
        stub = SimpleNamespace(save=lambda *args:recorded.append('save'),
                               publish_terminal=lambda *args:recorded.append('publish'))
        ns.update(recovery=stub,HERE=self.root,attempt=self.folder,binding=self.binding,
                  observe=SimpleNamespace(events=self.events))
        exec(compile(ast.Module(body=[copy.deepcopy(save)],type_ignores=[]),str(HERE/'run.py'),'exec'),ns)
        with self.assertRaises(SystemExit) as stopped:
            ns['save'](release,16000,None,None,None,None,self.history)
        self.assertEqual(stopped.exception.code,0)
        self.assertEqual(recorded,['save','publish'])

if __name__=='__main__':
    unittest.main(verbosity=2)
