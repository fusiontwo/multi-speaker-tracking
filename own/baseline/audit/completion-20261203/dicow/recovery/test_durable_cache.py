"""A native batch is committed only once the matching raw-origin line is complete."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parent))
import boot_guard as guard


class PrefixRecovery(unittest.TestCase):
    def setUp(self):
        scratch=tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root=Path(scratch.name)
        self.cache=self.root/'tokens'
        self.cache.mkdir()
        self.work=self.root/'decode-first'
        self.work.mkdir()
        self.trace=self.work/'batch-origins.jsonl'

    def batch(self,idx):
        meta=self.cache/f'{idx:05d}.json'
        payload=meta.with_suffix('.npz')
        payload.write_bytes(f'tokens-{idx}'.encode())
        meta.write_text(json.dumps(dict(raw_run=str(self.work),request=dict(index=idx),
                                        sha256=hashlib.sha256(payload.read_bytes()).hexdigest())))
        return dict(mode='raw',batch=idx,source=str(self.work),
                    receipt_sha256=hashlib.sha256(meta.read_bytes()).hexdigest())

    def commit(self,row):
        with self.trace.open('ab') as stream:
            stream.write(json.dumps(row).encode()+b'\n')

    def test_committed_and_idempotent(self):
        self.commit(self.batch(0))
        self.assertEqual(guard.checked_batches(self.root),1)
        self.assertEqual(guard.sync_new_batches(self.root,0),1)
        self.assertEqual(guard.sync_new_batches(self.root,1),1)
        self.assertFalse((self.cache/'uncommitted').exists())

    def test_incomplete_append_preserves_originals(self):
        self.commit(self.batch(0))
        second=self.batch(1)
        with self.trace.open('ab') as stream:
            stream.write(json.dumps(second).encode()[:19])
        trace_bytes=self.trace.read_bytes()
        partial={p.name:p.read_bytes() for p in self.cache.glob('00001.*')}
        self.assertEqual(guard.sync_new_batches(self.root,0),1)
        with self.assertRaises(AssertionError):
            guard.checked_batches(self.root)
        self.assertEqual(guard.checked_batches(self.root,recover_tail=True),1)
        self.assertEqual(guard.checked_batches(self.root,recover_tail=True),1)
        self.assertEqual(self.trace.read_bytes(),trace_bytes)
        for name,value in partial.items():
            self.assertFalse((self.cache/name).exists())
            self.assertEqual((self.cache/'uncommitted'/(hashlib.sha256(value).hexdigest()+'-'+name)).read_bytes(),value)
        self.work=self.root/'decode-resumed'
        self.work.mkdir()
        self.trace=self.work/'batch-origins.jsonl'
        self.commit(self.batch(1))
        self.assertEqual(guard.checked_batches(self.root),2)
        self.assertEqual(guard.sync_new_batches(self.root,1),2)

    def test_payload_before_metadata(self):
        data=self.cache/'00000.npz'
        data.write_bytes(b'partial')
        self.assertEqual(guard.checked_batches(self.root,recover_tail=True),0)
        self.assertEqual(next((self.cache/'uncommitted').iterdir()).read_bytes(),b'partial')

    def test_committed_corruption_fails_closed(self):
        self.commit(self.batch(0))
        data=self.cache/'00000.npz'
        data.write_bytes(b'changed')
        with self.assertRaises(AssertionError):
            guard.checked_batches(self.root,recover_tail=True)
        self.assertEqual(data.read_bytes(),b'changed')
        self.assertFalse((self.cache/'uncommitted').exists())

    def test_interior_gap_fails_closed(self):
        self.commit(self.batch(0))
        self.batch(1)
        self.commit(self.batch(2))
        with self.assertRaises(AssertionError):
            guard.checked_batches(self.root,recover_tail=True)
        self.assertTrue((self.cache/'00001.json').exists())

    def test_wrong_raw_owner_fails_closed(self):
        row=self.batch(0)
        row['source']=str(self.root/'decode-other')
        self.commit(row)
        with self.assertRaises(AssertionError):
            guard.checked_batches(self.root,recover_tail=True)


if __name__=='__main__':
    unittest.main()
