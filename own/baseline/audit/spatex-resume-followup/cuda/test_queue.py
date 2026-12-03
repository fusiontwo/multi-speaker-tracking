"""CPU-only test of admission, lock contention, occupancy and terminal publication."""
import fcntl
from pathlib import Path
import tempfile
import threading
from unittest.mock import patch
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import service


def main():
    with tempfile.TemporaryDirectory(dir=service.HERE) as tmp:
        root=Path(tmp)
        dest=root/'gpu-test'
        dest.mkdir()
        paths=[root/name for name in service.LOCKS]
        for p in paths:
            p.touch()
        calls=[]
        def assert_leases(held):
            for p in paths:
                with p.open('rb') as f:
                    try:
                        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
                    except BlockingIOError:
                        assert held
                    else:
                        assert not held
        second=threading.Event()
        state=service.state
        def observe(d,phase,**info):
            state(d,phase,**info)
            if info.get('waiting_for')==service.LOCKS[1]:
                second.set()
        def probe():
            assert_leases(True)
            calls.append('probe')
            return dict(compute_pids=[999] if calls==['probe'] else [],free_mib=15000)
        def wait(seconds):
            assert seconds==20
            assert_leases(False)
            calls.append('deferred')
        def work(d,gpu):
            assert_leases(True)
            assert not gpu['compute_pids']
            calls.append('admitted')
            raise RuntimeError('injected bounded worker failure')
        done=[]
        with patch.multiple(service,HERE=root,ART=root,release_check=lambda:None,probe=probe,work=work,state=observe), \
                patch.object(service.time,'sleep',wait):
            with paths[1].open('rb') as f:
                fcntl.flock(f,fcntl.LOCK_EX)
                thread=threading.Thread(target=lambda:done.append(service.serve(dest)))
                thread.start()
                assert second.wait(5) and not calls
            thread.join(5)
            assert done==[False] and calls==['probe','deferred','probe','admitted']
            assert service.read(root/'status.json')['phase']=='failed'
            assert 'injected bounded worker failure' in (root/'RESULT.md').read_text()
            assert_leases(False)
    print('PASS: blocked second lock, busy GPU released both locks, idle admission, terminal failure publication')


if __name__=='__main__':
    main()
