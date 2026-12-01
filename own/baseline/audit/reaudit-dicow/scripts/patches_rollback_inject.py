"""Inject a failure into the patched table build (fix v2 all-or-nothing write) and run tools/results.py of a sandbox.

    python3 patches_guarded_run.py SANDBOX patches_rollback_inject.py MODE

MODE: after-manifest   -> RuntimeError at the start of update_comparison (master_evaluation.csv and the manifest already written)
      second-write     -> RuntimeError on the 2nd publish_protocol_audit.write call (master_evaluation.csv written, manifest not)
      interrupt        -> KeyboardInterrupt at the start of update_comparison
Only the sandbox is touched (the guard refuses writes outside it). Independent DiCoW re-audit, phase 1.
"""
import os
import runpy
import sys

mode = sys.argv[1]
tools = os.path.join(os.getcwd(), 'tools')
sys.path.insert(0, tools)
import publish_protocol_audit as p  # noqa: E402

if mode in ('after-manifest', 'interrupt'):
    def broken(*args, **kwargs):
        import hashlib
        digest = lambda f: hashlib.sha256(open(f, 'rb').read()).hexdigest() if os.path.isfile(f) else None
        print('INJECT failure in update_comparison; at injection master_evaluation.csv', digest('master_evaluation.csv'),
              'manifest', digest('official_protocol_manifest.json'), 'evidence/results.csv', digest('evidence/results.csv'), file=sys.stderr)
        raise (KeyboardInterrupt if mode == 'interrupt' else RuntimeError)('injected')
    p.update_comparison = broken
elif mode == 'second-write':
    original, calls = p.write, []
    def broken(path, content):
        calls.append(str(path))
        if len(calls) == 2:
            print('INJECT failure on write', path, 'after', calls[0], file=sys.stderr)
            raise RuntimeError('injected')
        return original(path, content)
    p.write = broken
else:
    raise SystemExit('unknown mode')
sys.argv = [os.path.join(tools, 'results.py')]
runpy.run_path(os.path.join(tools, 'results.py'), run_name='__main__')
