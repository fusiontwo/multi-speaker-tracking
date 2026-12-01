"""Inject a failure into the v3 table build AFTER evidence/diagnostic-results.csv was rewritten (the step v3 added to the
all-or-nothing set) and run tools/results.py of a sandbox under the guard:
    python3 patches_guarded_run.py SANDBOX p2a_patches_rollback_v3.py
The original diagnostic export runs and writes its file, then a RuntimeError is raised. Independent DiCoW re-audit, phase 2a."""
import hashlib
import os
import runpy
import sys

tools = os.path.join(os.getcwd(), 'tools')
sys.path.insert(0, tools)
import diagnostic_results as d  # noqa: E402

original = d.export
def broken(folder):
    rows = original(folder)
    digest = lambda f: hashlib.sha256(open(f, 'rb').read()).hexdigest() if os.path.isfile(f) else None
    print('INJECT after diagnostic export; diagnostic-results.csv now', digest('evidence/diagnostic-results.csv'),
          'master_evaluation.csv', digest('master_evaluation.csv'), file=sys.stderr)
    raise RuntimeError('injected after the diagnostic export')
d.export = broken
sys.argv = [os.path.join(tools, 'results.py')]
runpy.run_path(os.path.join(tools, 'results.py'), run_name='__main__')
