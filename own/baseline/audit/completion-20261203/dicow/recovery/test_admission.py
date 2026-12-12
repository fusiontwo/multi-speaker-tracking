"""Test the actual guard's shared file leases and its launch boundary with a controlled clock."""
import fcntl
import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('boot_guard',HERE/'boot_guard.py')
guard=importlib.util.module_from_spec(spec)
spec.loader.exec_module(guard)


def held(path):
    with path.open('a') as file:
        try:
            fcntl.flock(file,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        return False


class AdmissionTest(unittest.TestCase):
    def setUp(self):
        folder=self.enterContext(tempfile.TemporaryDirectory())
        self.folder=Path(folder)
        self.enterContext(patch.object(guard,'RESOURCE_DIR',self.folder))

    def test_decode_owns_gpu_through_exception(self):
        lock=self.folder/'active-gpu.lock'
        def fail(*args):
            self.assertTrue(held(lock))
            raise RuntimeError('worker exception')
        with patch.object(guard,'supervise',side_effect=fail), self.assertRaises(RuntimeError):
            guard.launch([], 'decode','12G','9G',10*guard.GIB)
        self.assertFalse(held(lock))

    def test_scorer_does_not_claim_cuda(self):
        lock=self.folder/'active-gpu.lock'
        with patch.object(guard,'supervise',side_effect=lambda *a:self.assertFalse(held(lock))):
            guard.launch([], 'scorer','3G','2400M',2700*2**20)

    def test_admission_restarts_twenty_seconds_after_pressure(self):
        now=[0]
        called=[]
        def host():
            return dict(available=40*guard.GIB,swap_used=6*guard.GIB,
                        disk_free=50_000_000_000,full_psi10=(0.1 if now[0]==10 else 0))
        def start(argv,check):
            self.assertTrue(held(self.folder/'admission.lock'))
            self.assertTrue(check)
            for arg in ('MemoryHigh=9G','MemoryMax=12G','MemorySwapMax=0','BindsTo=dicow-nsf-b-boot-guard-1204.service'):
                self.assertIn(arg,argv)
            called.append(now[0])
        for name,obj in [('host',host),('foreign_cuda',lambda:[]),('props',lambda:{'ActiveState':'inactive'}),
                         ('prepare_cache',lambda:161),('sync_new_batches',lambda *a:161)]:
            self.enterContext(patch.object(guard,name,obj))
        self.enterContext(patch.object(guard.time,'monotonic',side_effect=lambda:now[0]))
        self.enterContext(patch.object(guard.time,'sleep',side_effect=lambda n:now.__setitem__(0,now[0]+n)))
        self.enterContext(patch.object(guard.subprocess,'run',side_effect=start))
        start_index,committed,_=guard.start_admitted(['test'], 'decode','12G','9G')
        self.assertEqual((start_index,committed,called),(161,161,[31]))
        self.assertFalse(held(self.folder/'admission.lock'))

    def test_same_lock_used_by_bounded_worker(self):
        bounded=HERE.parent.parent/'resources/bounded.py'
        self.assertEqual(guard.HERE.parent.parent/'resources',bounded.parent)
        for name in ("active-gpu.lock","admission.lock"):
            self.assertIn("HERE/'"+name+"'",bounded.read_text())

    def test_native_prefix(self):
        self.assertEqual(guard.checked_batches(),guard.cached())
        self.assertGreaterEqual(guard.cached(),161)


if __name__=='__main__':
    unittest.main(verbosity=2)
