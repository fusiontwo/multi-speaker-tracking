"""Exercise lease timeout, exclusion and one-shot takeover with scratch files and no GPU."""
import fcntl
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import one_shot as q


def follower(folder):
    q.OUT = q.ART = Path(folder)
    def fake_dispatch(seconds):
        assert seconds >= 0
        for name in ('large-gpu.lock', 'dicow-second-gpu.lock'):
            with (q.ART/name).open('r') as other:
                try:
                    fcntl.flock(other,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                raise AssertionError(f'lease missing: {name}')
        (q.OUT/'simulated-attempt').open('x').close()
        q.status(state='complete')
        return 0
    with patch.object(q,'dispatch',fake_dispatch):
        sys.exit(q.follow_after_timeout())


class QueueTest(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder=Path(tmp.name)
        patcher=patch.multiple(q,OUT=self.folder,ART=self.folder)
        patcher.start()
        self.addCleanup(patcher.stop)
        for name in ('large-gpu.lock','dicow-second-gpu.lock'):
            (self.folder/name).touch()
        q.status(state='queue_expired',queued=q.stamp())

    def test_two_followers_wait_then_one_dispatch(self):
        # spawn avoids inheriting the parent's lease FD.
        ctx=mp.get_context('spawn')
        with (self.folder/'large-gpu.lock').open() as lease:
            fcntl.flock(lease,fcntl.LOCK_EX)
            a=ctx.Process(target=follower,args=(self.folder,))
            a.start()
            for _ in range(500):
                if (self.folder/'original-lock-timeout.json').is_file():
                    break
                time.sleep(.01)
            self.assertTrue((self.folder/'original-lock-timeout.json').is_file())
            b=ctx.Process(target=follower,args=(self.folder,))
            b.start()
            b.join(5)
            self.assertEqual(b.exitcode,0)
            self.assertFalse((self.folder/'simulated-attempt').exists())
        a.join(5)
        self.assertEqual(a.exitcode,0)
        self.assertTrue((self.folder/'simulated-attempt').is_file())
        self.assertEqual(q.follow_after_timeout(),0)

    def test_prior_attempt_is_terminal(self):
        (self.folder/'attempt-claim.json').write_text('{}')
        with self.assertRaises(RuntimeError):
            q.follow_after_timeout()
        with self.assertRaises(FileExistsError):
            q.hold()
        q.status(state='stopped',exit_code=124)
        self.assertEqual(q.follow_after_timeout(),124)

if __name__=='__main__':
    unittest.main()
