"""Finish only pending native AISHELL-4 sides, using the original registered worker."""
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time

base = Path.cwd()
sys.path.insert(0, str(base/'audit/completion-20261203/diarizen'))
import overnight
suite = overnight.suite
worker = Path(overnight.__file__)
reg = suite.load(suite.REG)
ref_lines = (suite.DATA/'rttm').read_bytes().splitlines(keepends=True)

def admissions_closed():
    # The original job can publish its current meeting during final saving.
    # This dated boundary applies only to the December 6 window.
    return 1796583911 <= time.time() < 1796584511

def share_new_powerset_files(attempt, cache):
    # Both native hooks serialize the same FP32 output. Preserve both paths and all bytes.
    for capture in sorted(attempt.glob('powerset-*.npy')):
        batched = cache / capture.name.replace('powerset-', 'seg-', 1)
        receipt = batched.with_suffix('.json')
        if not receipt.is_file() or capture.samefile(batched):
            continue
        if capture.stat().st_size != batched.stat().st_size or suite.sha(capture) != suite.load(receipt)['sha256']:
            continue
        sibling = capture.with_suffix('.link')
        os.link(batched, sibling)
        os.replace(sibling, capture)

with (suite.OUT/'job.lock').open('a') as lock:
    fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
    for uid in reg['run_order']:
        if admissions_closed():sys.exit(0)
        folder = suite.OUT/uid
        if (folder/'stages.json').exists():
            continue
        folder.mkdir(exist_ok=True)
        ref = folder/'reference.rttm'
        if not ref.exists():
            ref.write_bytes(b''.join(l for l in ref_lines if l.split()[1].decode()==uid))
        row = next(r for r in reg['rows'] if r['uri']==uid)
        assert suite.sha(ref)==row['reference_sha256'] and suite.sha(row['path'])==row['flac_sha256']
        for side in suite.ENVS:
            dest=folder/side
            dest.mkdir(exist_ok=True)
            if (dest/'score.json').is_file():
                continue
            done=dest/'inference.json'
            if not done.exists():
                if admissions_closed():sys.exit(0)
                attempt=dest/('attempt-'+str(time.time_ns()))
                attempt.mkdir()
                with (attempt/'native.log').open('w') as f:
                    capture_storage=base/'audit/final-20261206/diarizen_capture.py'
                    # Return freed glibc arenas between native inference batches on the shared host.
                    env = dict(os.environ, MALLOC_ARENA_MAX="2", MALLOC_TRIM_THRESHOLD_="131072")
                    child=subprocess.Popen([suite.python(side),'-IBu',capture_storage,worker,suite.REG,uid,side,attempt],stdout=f,stderr=subprocess.STDOUT,env=env)
                    linked=False
                    while child.poll() is None:
                        stage=attempt/'progress.json'
                        if not linked and stage.is_file() and suite.load(stage)['stage'] in ('embeddings','clustering','inference complete'):
                            share_new_powerset_files(attempt,dest/'batch-cache')
                            linked=True
                        time.sleep(2)
                    if child.returncode:
                        raise subprocess.CalledProcessError(child.returncode,child.args)
                    if not linked:
                        share_new_powerset_files(attempt,dest/'batch-cache')
                suite.save(done,dict(attempt=attempt.name,receipt_sha256=suite.sha(attempt/'receipt.json')))
            receipt=suite.load(done)
            attempt=dest/receipt['attempt']
            hyp=attempt/'hyp.rttm'
            assert suite.load(attempt/'receipt.json')['rttm_sha256']==suite.sha(hyp)
            suite.save(dest/'score.json',dict(**suite.score(dest,uid,ref,[hyp]),rttm_sha256=suite.sha(hyp),inference_receipt_sha256=receipt['receipt_sha256']))
        subprocess.run([suite.python('comparison'),'-IB',worker,'compare',folder],check=True)
        suite.report(reg)
    pooled={}
    for side in suite.ENVS:
        dest=suite.OUT/('pooled-'+side)
        dest.mkdir(exist_ok=True)
        hyps=[suite.OUT/u/side/suite.load(suite.OUT/u/side/'inference.json')['attempt']/'hyp.rttm' for u in reg['native_roster']]
        pooled[side]=suite.score(dest,'ALL',suite.DATA/'rttm',hyps)
        for key,value in pooled[side]['components_us'].items():
            assert value==sum(suite.load(suite.OUT/u/side/'score.json')['components_us'][key] for u in reg['native_roster'])
    suite.save(suite.OUT/'complete.json',dict(finished_utc=suite.now(),reg_sha256=suite.sha(suite.REG),recordings=len(reg['rows']),pooled=pooled))
