"""Run a package tool inside a sandbox copy with a CPython audit hook that refuses every write outside the sandbox.

    python3 patches_guarded_run.py SANDBOX_PACKAGE_ROOT TOOL.py [ARGS...]

Refused (raises PermissionError inside the tool): opening for write/append/create, rename/replace, remove, rmdir, mkdir, chmod,
truncate, utime, symlink, link, rmtree under the real artifacts root (/home/yereum/speech-official-XyMSS1) or the real package
root (/home/yereum/proj/multi-speaker/own/baseline), except append-mode opens of the two already existing empty lock files the
table code flocks (.artifacts/metrics-publish.lock and outputs/*/.audit.lock), which do not change any byte. Subprocesses other
than git are refused and logged. Every refused or allowed-exception event is printed to stderr with the prefix GUARD.
CUDA is hidden. Written by the independent DiCoW re-audit (phase 1); it changes nothing in the real tree.
"""
import os
import runpy
import sys

os.environ['CUDA_VISIBLE_DEVICES'] = ''
ARTIFACTS = os.path.realpath('/home/yereum/speech-official-XyMSS1')
REAL = os.path.realpath('/home/yereum/proj/multi-speaker/own/baseline')
ALLOWED_REAL_WRITE = os.path.join(REAL, 'audit/reaudit-dicow') + os.sep
sandbox = os.path.realpath(sys.argv[1])
tool = sys.argv[2]
assert not sandbox.startswith(REAL), 'the sandbox must not be the real package'


def protected(path, dir_fd=None):
    if path is None or isinstance(path, int):
        return False
    try:
        name = os.fsdecode(path)
        if dir_fd is not None and not os.path.isabs(name):  # dir_fd-relative call (shutil.rmtree): resolve against that directory
            name = os.path.join(os.readlink(f'/proc/self/fd/{dir_fd}'), name)
        p = os.path.realpath(name)
    except Exception:
        return False
    if p.startswith(ALLOWED_REAL_WRITE):
        return False
    return p == ARTIFACTS or p.startswith(ARTIFACTS + os.sep) or p == REAL or p.startswith(REAL + os.sep)


def lockfile(path, mode):
    p = os.path.realpath(os.fsdecode(path))
    return (mode in ('a', 'ab') and os.path.isfile(p) and os.path.getsize(p) == 0
            and (p == os.path.join(ARTIFACTS, 'metrics-publish.lock') or p.endswith('/.audit.lock')))


def hook(event, args):
    if event == 'open':
        path, mode, flags = args
        writing = (isinstance(mode, str) and any(c in mode for c in 'wax+')) or (
            mode is None and isinstance(flags, int) and flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND))
        if writing and protected(path):
            if isinstance(mode, str) and lockfile(path, mode):
                print('GUARD allowed lock open', path, mode, file=sys.stderr)
                return
            print('GUARD refused open', path, mode, flags, file=sys.stderr)
            raise PermissionError(f'guard: write to protected path {path}')
    elif event in ('os.rename', 'shutil.copyfile', 'shutil.copytree', 'os.link', 'os.symlink'):
        targets = args[:2]
        if any(protected(t) for t in targets[1:2]) or (event == 'os.rename' and protected(targets[0])):
            print('GUARD refused', event, args[:2], file=sys.stderr)
            raise PermissionError(f'guard: {event} on protected path')
    elif event in ('os.remove', 'os.rmdir', 'os.mkdir', 'os.chmod', 'os.truncate', 'os.utime', 'shutil.rmtree', 'os.chown'):
        dir_fd = args[-1] if event in ('os.remove', 'os.rmdir', 'os.mkdir', 'shutil.rmtree') and isinstance(args[-1], int) else None
        if protected(args[0], dir_fd):
            print('GUARD refused', event, args[0], file=sys.stderr)
            raise PermissionError(f'guard: {event} on protected path {args[0]}')
    elif event == 'subprocess.Popen':
        executable, argv = args[0], args[1]
        first = os.path.basename(os.fsdecode(argv[0] if isinstance(argv, (list, tuple)) else str(argv).split()[0]))
        # GUARD_ALLOW_SCRIPTS: basenames of sandbox scripts (read beforehand, writing only below the sandbox) that may run as
        # unguarded child processes, e.g. status_levels.py; nothing else but git.
        allowed = [x for x in os.environ.get('GUARD_ALLOW_SCRIPTS', '').split(',') if x]
        script = os.fsdecode(argv[1]) if isinstance(argv, (list, tuple)) and len(argv) > 1 else ''
        if first.startswith('python') and os.path.realpath(script).startswith(sandbox + os.sep) and os.path.basename(script) in allowed:
            print('GUARD allowed child', argv[:2], file=sys.stderr)
            return
        if first != 'git':
            print('GUARD refused subprocess', argv, file=sys.stderr)
            raise PermissionError(f'guard: subprocess {argv}')


sys.addaudithook(hook)
os.chdir(sandbox)
sys.argv = [tool] + sys.argv[3:]
sys.path.insert(0, os.path.dirname(os.path.abspath(tool)))
runpy.run_path(tool, run_name='__main__')
