"""PHASE 4 item 4 (PROTOCOL.md "Registered 2026-11-30 22:15 KST"): LS-EEND research execution path, one AMI meeting.

Run every step with the copy-installed interpreter and -B (no .pyc anywhere):
    E=.artifacts/env/lseend-copyinstall-20261130
    nice -n 10 env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 $E/bin/python -B recipes/lseend_research_20261130.py <step>
Steps (in order); each writes only under .artifacts/outputs/lseend-research-20261130/ (<step>.json there), `record` writes
evidence/inputs/lseend-research-20261130.json:
  env-check  inode separation of the new environment from env/lseend (A), env/lseend-independent (B), both Lightning overlays and
             the uv CPython that A and B share; st_nlink of every new file; RECORD hashes; freeze = locks; content = A.
  source     git archive of the pinned commit (locks/sources.json) + the two recorded patches applied to the copy; every file
             compared with the tree the stored runs used (.artifacts/src/lseend, read only).
  prepare    IS1009a (meeting choice: see MEETING_REASON): 8 kHz input by the recorded ffmpeg soxr command, Kaldi files from the BUT
             only_words RTTM, empty training dir, evaluation.yaml (released AMI infer YAML, only path/worker keys changed), a
             checkpoint folder holding a symlink to the verified checkpoint; all compared with the stored run A.
  run        the release's Lightning test entry (train_dia_fintun_real.py --configs --test_from_folder) as the stored runs ran it,
             CPU, nice 10, /usr/bin/time -v, python -B -v (import provenance), /proc maps sampling, MemAvailable guard 20 GiB.
  compare    logits and h5 against the stored outputs of A and B bit for bit; official metrics.py gen_ref (collar 0, threshold 0.5,
             median 1, 10 ms labels) on the new and on the stored h5; the 100 ms test/preliminary_DER the run printed.
  streaming  secondary timing: the released frame-by-frame decoder (streaming_infer_dia.streaming_predict) and the offline
             model.test on the same extract_fbank features, timed; compared with the stored streaming logits.
  record     evidence/inputs/lseend-research-20261130.json (also the interface facts, each checked against the cited line).
"""
import argparse
import base64
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import time
from decimal import Decimal
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
ROOT = (BASE / '.artifacts').resolve()
NEW = ROOT / 'env/lseend-copyinstall-20261130'
OUT = ROOT / 'outputs/lseend-research-20261130'
SRC = OUT / 'source'                      # export root; the release tree is SRC/LS-EEND
TREE = SRC / 'LS-EEND'
WORK = OUT / 'work'                       # 8 kHz wav + Kaldi files of the one meeting
RUN = OUT / 'lightning-run'               # cwd of the official run (it writes ./outputs/data/...)
STREAM = OUT / 'streaming-run'
CACHE = OUT / 'cache'                     # matplotlib / numba / XDG caches kept out of the environments
RECORD = BASE / 'evidence/inputs/lseend-research-20261130.json'
UID, SPLIT = 'IS1009a', 'test'
STORED = {'A': ROOT / 'outputs/lseend-native-test', 'B': ROOT / 'outputs/lseend-native-independent-test'}
STORED_STREAM = ROOT / 'outputs/lseend-streaming-test' / UID
CKPT = ROOT / 'models/lseend/ami.ckpt'
STORED_TREE = ROOT / 'src/lseend'
PRED_REL = 'outputs/data/onl_allspk_version_10w_ver_204_ch_ver_88/preds'
UV_CPYTHON = Path('/home/yereum/.local/share/uv/python/cpython-3.10.22-linux-x86_64-gnu')
OTHERS = {'A': ROOT / 'env/lseend', 'A_overlay': ROOT / 'env/lseend-lightning-overlay',
          'B': ROOT / 'env/lseend-independent', 'B_overlay': ROOT / 'env/lseend-independent-lightning-overlay',
          'uv_cpython_3.10.22_shared_by_A_and_B': UV_CPYTHON}
SITE = 'lib/python3.10/site-packages'
MEM_FLOOR_KB = 20 * 1024 * 1024
MEETING_REASON = ('IS1009a, AMI eval (test): the meeting of the earlier fresh-sample check (evidence/inputs/'
                  'fresh-sample-check-20261128-1725.json, "AMI test IS1009a (the runner\'s pilot recording)": recipes/'
                  'lseend_official_test_step.py takes min(roster, key=frames) without --full); it is also the first meeting of '
                  'src/ami/lists/test.meetings.txt. Chosen before this run, not by score. It is the shortest eval meeting '
                  '(838.8 s), so long-recording figures come from the stored full-split runs, not from it.')
THREAD_ENV = dict(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
                  NUMEXPR_NUM_THREADS='1', NUMBA_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1',
                  MPLCONFIGDIR=str(CACHE / 'matplotlib'), NUMBA_CACHE_DIR=str(CACHE / 'numba'),
                  XDG_CACHE_HOME=str(CACHE / 'xdg'))
for key, value in THREAD_ENV.items():
    os.environ[key] = value


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def save(name, value):
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / name
    temporary = path.with_suffix('.pending')
    temporary.write_text(json.dumps(value, indent=1, sort_keys=True) + '\n')
    temporary.replace(path)
    return value


def load(name):
    return json.loads((OUT / name).read_text())


def mem_available_kb():
    for line in Path('/proc/meminfo').read_text().splitlines():
        if line.startswith('MemAvailable:'):
            return int(line.split()[1])
    raise RuntimeError('no MemAvailable')


# ----------------------------------------------------------------------------------------------------------------- env-check
def walk(top):
    """Every entry under top without following symlinks: {relative path: os.stat_result (lstat)}."""
    out = {}
    for directory, dirs, files in os.walk(top, followlinks=False):
        for name in dirs + files:
            path = Path(directory) / name
            out[str(path.relative_to(top))] = os.lstat(path)
    return out


def norm(name):
    return re.sub(r'[-_.]+', '-', name).lower()


def read_pins(path):
    pins = {}
    for line in Path(path).read_text().splitlines():
        if line and not line.startswith('#'):
            name, version = line.split('==', 1)
            pins[norm(name)] = version
    return pins


def verify_records(site):
    """Check every RECORD line (sha256 + size) of every dist-info under site."""
    import csv
    summary = dict(dists=0, files=0, mismatched=[], missing=[])
    for record in sorted(site.glob('*.dist-info/RECORD')):
        summary['dists'] += 1
        for parts in csv.reader(record.read_text().splitlines()):
            if len(parts) != 3 or not parts[1]:
                continue
            target = (site / parts[0]).resolve() if not parts[0].startswith('/') else Path(parts[0])
            summary['files'] += 1
            if not target.exists():
                summary['missing'].append(parts[0])
                continue
            algo, digest = parts[1].split('=', 1)
            h = hashlib.new(algo, target.read_bytes()).digest()
            if base64.urlsafe_b64encode(h).rstrip(b'=').decode() != digest or (parts[2] and int(parts[2]) != target.stat().st_size):
                summary['mismatched'].append(parts[0])
    return summary


def compare_content(left, right, skip=('__pycache__',)):
    """Regular files under left and right (same relative path), ignoring the skip folders (and *.pyc when __pycache__ is skipped,
    i.e. bytecode written by earlier runs): equal / differing / one-sided."""
    def files(top):
        out = {}
        for rel, st in walk(top).items():
            parts = Path(rel).parts
            if (any(p in skip for p in parts) or ('__pycache__' in skip and rel.endswith('.pyc'))
                    or not os.path.isfile(top / rel) or os.path.islink(top / rel)):
                continue
            out[rel] = st.st_size
        return out
    a, b = files(left), files(right)
    differing = [rel for rel in sorted(set(a) & set(b)) if a[rel] != b[rel] or sha(left / rel) != sha(right / rel)]

    def normalised(path):
        """Env path -> <ENV>; RECORD lines of console scripts lose their hash/size (the scripts embed the env path)."""
        text = path.read_text()
        for env_root in (str(NEW), str(OTHERS['A'])):   # longer path first (A's path is a prefix of NEW's)
            text = text.replace(env_root, '<ENV>')
        if path.name == 'RECORD':
            text = '\n'.join(line.split(',')[0] if line.startswith(('../../../bin/', 'bin/')) else line for line in text.splitlines())
        return text
    unexplained = []
    for rel in differing:
        try:
            if normalised(left / rel) == normalised(right / rel):
                continue
        except UnicodeDecodeError:
            pass
        unexplained.append(rel)
    return dict(left=str(left), right=str(right), compared=len(set(a) & set(b)), equal=len(set(a) & set(b)) - len(differing),
                differing=differing, differing_only_by_env_path_in_script_shebang_or_its_RECORD_hash=sorted(set(differing) - set(unexplained)),
                differing_unexplained=unexplained, only_left=sorted(set(a) - set(b)), only_right=sorted(set(b) - set(a)))


def env_check(_):
    new = walk(NEW)
    regular = {rel: st for rel, st in new.items() if not os.path.islink(NEW / rel) and os.path.isfile(NEW / rel)}
    new_ids = {(st.st_dev, st.st_ino): rel for rel, st in new.items()}
    inode_counts = {}
    for st in regular.values():
        inode_counts[(st.st_dev, st.st_ino)] = inode_counts.get((st.st_dev, st.st_ino), 0) + 1
    multi = [rel for rel, st in regular.items() if st.st_nlink > 1]
    multi_outside = [rel for rel, st in regular.items() if st.st_nlink > inode_counts[(st.st_dev, st.st_ino)]]
    shared = {}
    sizes = {}
    for name, top in OTHERS.items():
        other = walk(top)
        sizes[name] = dict(entries=len(other), regular_files=sum(1 for rel in other if os.path.isfile(top / rel)
                                                                  and not os.path.islink(top / rel)))
        hits = [new_ids[(st.st_dev, st.st_ino)] for st in other.values() if (st.st_dev, st.st_ino) in new_ids]
        shared[name] = dict(count=len(hits), examples=hits[:10])
    links = {rel: os.readlink(NEW / rel) for rel in new if os.path.islink(NEW / rel)}
    links_outside = {rel: target for rel, target in links.items()
                     if not str((NEW / rel).resolve()).startswith(str(NEW) + '/') and (NEW / rel).resolve() != NEW}
    venv_python = (NEW / 'bin/python').resolve()
    base_prefix = subprocess.run([str(NEW / 'bin/python'), '-I', '-B', '-c',
                                  'import sys, json; print(json.dumps([sys.prefix, sys.base_prefix, sys.version, sys.flags.no_user_site]))'],
                                 check=True, capture_output=True, text=True).stdout
    lock = read_pins(BASE / 'locks/environments/lseend.txt')
    overlay_lock = read_pins(BASE / 'locks/lseend-lightning-overlay.txt')
    build = OUT / 'env-build'
    freeze = read_pins(build / 'freeze-site.txt')
    freeze_overlay = read_pins(build / 'freeze-overlay.txt')
    a_dists = {norm(p.name.removesuffix('.dist-info').rsplit('-', 1)[0]): p.name.removesuffix('.dist-info').rsplit('-', 1)[1]
               for p in (OTHERS['A'] / SITE).glob('*.dist-info')}
    result = dict(
        environment=str(NEW),
        entries=len(new), regular_files=len(regular), symlinks=len(links),
        regular_files_with_nlink_gt_1=len(multi), regular_files_linked_outside_the_new_environment=multi_outside,
        shared_inodes_with=shared, other_trees=sizes,
        symlinks_resolving_outside_the_new_environment=links_outside,
        venv_python=str(venv_python), venv_python_inside_new_environment=str(venv_python).startswith(str(NEW) + '/'),
        interpreter_prefixes=json.loads(base_prefix),
        pyvenv_cfg=(NEW / 'pyvenv.cfg').read_text(),
        freeze_equals_lock=freeze == lock, freeze_vs_lock_differences=sorted(set(freeze.items()) ^ set(lock.items())),
        overlay_freeze_equals_lock=freeze_overlay == overlay_lock,
        overlay_freeze_vs_lock_differences=sorted(set(freeze_overlay.items()) ^ set(overlay_lock.items())),
        site_dists_equal_A_installed=a_dists == freeze, site_vs_A_installed_differences=sorted(set(a_dists.items()) ^ set(freeze.items())),
        record_check_site=verify_records(NEW / SITE), record_check_overlay=verify_records(NEW / 'lightning-overlay'),
        content_site_vs_A=compare_content(OTHERS['A'] / SITE, NEW / SITE),
        content_overlay_vs_A=compare_content(OTHERS['A_overlay'], NEW / 'lightning-overlay'),
        content_base_python_vs_uv_cpython=compare_content(UV_CPYTHON, NEW / 'base-python' / UV_CPYTHON.name, skip=()),
        build_log=str(build / 'build.log'), build_log_sha256=sha(build / 'build.log'),
        network_downloads=[line for line in (build / 'build.log').read_text().splitlines() if 'Download' in line],
    )
    result['independent'] = (all(v['count'] == 0 for v in shared.values()) and not multi_outside and not links_outside
                              and result['venv_python_inside_new_environment'])
    # a second call after the runs checks that nothing was written into the environment (-B, NUMBA_CACHE_DIR, MPLCONFIGDIR)
    save('env-check-after-runs.json' if (RUN / 'outputs').exists() else 'env-check.json', result)
    print(json.dumps({k: v for k, v in result.items() if not k.startswith('content') and not k.startswith('record')}, indent=1)[:4000])
    for key in ('content_site_vs_A', 'content_overlay_vs_A', 'content_base_python_vs_uv_cpython'):
        c = result[key]
        print(key, 'compared', c['compared'], 'equal', c['equal'], 'differing', len(c['differing']), 'unexplained',
              c['differing_unexplained'], 'onlyA', len(c['only_left']), c['only_left'][:5], 'onlyNEW', len(c['only_right']), c['only_right'][:5])
    for key in ('record_check_site', 'record_check_overlay'):
        print(key, {k: (v if not isinstance(v, list) else v[:5]) for k, v in result[key].items()})


# -------------------------------------------------------------------------------------------------------------------- source
def git(*args, text=False):
    return subprocess.run(['git', '-C', str(STORED_TREE), *args], check=True, capture_output=True, text=text).stdout


def source(_):
    commit = json.loads((BASE / 'locks/sources.json').read_text())['lseend']['commit']
    if SRC.exists():
        raise SystemExit(f'{SRC} exists')
    SRC.mkdir(parents=True)
    subprocess.run(['tar', '-x', '-C', str(SRC)], input=git('archive', commit, 'LS-EEND'), check=True)
    listing = git('ls-tree', '-r', commit, 'LS-EEND', text=True).splitlines()
    blob_mismatch = []
    for line in listing:
        meta, path = line.split('\t')
        if (SRC / path).read_bytes() != git('cat-file', 'blob', meta.split()[2]):
            blob_mismatch.append(path)
    patches = ['lseend-oracle-sad-frames.patch', 'lseend-real-checkpoint.patch']   # tools/bootstrap.py PATCH['lseend']
    for name in patches:   # GNU patch on the plain export (no git repository around it)
        subprocess.run(['patch', '-p1', '--forward', '--no-backup-if-mismatch', '-d', str(SRC), '-i', str(BASE / 'patches' / name)],
                       check=True)
    tracked = sorted(line.split('\t')[1] for line in listing)
    compared = {path: (SRC / path).read_bytes() == (STORED_TREE / path).read_bytes() for path in tracked}
    exported = sorted(str(p.relative_to(SRC)) for p in TREE.rglob('*') if p.is_file())
    result = dict(commit=commit, tracked_files=len(tracked), archive_equals_blobs=not blob_mismatch, blob_mismatch=blob_mismatch,
                  patches={n: sha(BASE / 'patches' / n) for n in patches},
                  files_equal_to_stored_tree=sum(compared.values()), files_different_from_stored_tree=[p for p, ok in compared.items() if not ok],
                  extra_files_in_export=sorted(set(exported) - set(tracked)),
                  key_files={p: sha(SRC / p) for p in ('LS-EEND/train_dia_fintun_real.py', 'LS-EEND/train/oln_tfm_enc_dec_spk_pit_on_the_fly.py',
                                                       'LS-EEND/metrics.py', 'LS-EEND/streaming_infer_dia.py',
                                                       'LS-EEND/conf/spk_onl_conformer_retention_enc_dec_nonautoreg_ami_infer.yaml')},
                  stored_configuration=json.loads((STORED['A'] / 'configuration.json').read_text()))
    cfg = result['stored_configuration']
    result['matches_stored_configuration'] = dict(
        native_test_step=result['key_files']['LS-EEND/train/oln_tfm_enc_dec_spk_pit_on_the_fly.py'] == cfg['native_test_step_sha256'],
        patched_entry=result['key_files']['LS-EEND/train_dia_fintun_real.py'] == cfg['patched_entry_sha256'],
        scorer=result['key_files']['LS-EEND/metrics.py'] == cfg['scorer_sha256'],
        patch=sha(BASE / 'patches/lseend-real-checkpoint.patch') == cfg['patch_sha256'])
    save('source.json', result)
    print(json.dumps(result, indent=1))


# ------------------------------------------------------------------------------------------------------------------- prepare
def prepare(_):
    import hyperpyyaml
    import soundfile as sf
    import yaml
    rows = [r for r in json.loads((ROOT / 'data/ami/manifest.json').read_text()) if r['channel'] == 'ihm']
    official = (ROOT / 'src/ami/lists/test.meetings.txt').read_text().split()
    assert {r['session'] for r in rows} == set(official) and len(rows) == 16
    row = next(r for r in rows if r['session'] == UID)
    assert row == min(rows, key=lambda r: r['frames']) and official[0] == UID   # the documented reasons for the choice
    stored = {k: {r['uid']: r for r in json.loads((v / 'recordings.json').read_text())}[UID] for k, v in STORED.items()}
    WORK.mkdir(parents=True, exist_ok=False)
    audio = ROOT / 'data/ami' / row['file']
    assert sha(audio) == row['sha256'] == stored['A']['raw_sha256']
    wav = WORK / (UID + '.wav')
    command = ['ffmpeg', '-nostdin', '-loglevel', 'error', '-threads', '1', '-i', str(audio),
               '-af', 'aresample=8000:resampler=soxr', '-c:a', 'pcm_s16le', str(wav)]
    subprocess.run(command, check=True)
    info, raw_info = sf.info(wav), sf.info(audio)
    assert info.channels == 1 and info.samplerate == 8000
    ref = ROOT / 'src/ami/only_words/rttms' / SPLIT / (UID + '.rttm')
    tables = {'segments': [], 'utt2spk': [], 'reco2dur': [f'{UID} {info.frames/8000:.8f}'], 'wav.scp': [f'{UID} {wav}']}
    for idx, line in enumerate(ref.read_text().splitlines()):          # = recipes/lseend_ami.py prepare()
        fields = line.split()
        end = Decimal(fields[3]) + Decimal(fields[4])
        tables['segments'].append(f'{UID}-{idx} {UID} {fields[3]} {end}')
        tables['utt2spk'].append(f'{UID}-{idx} {fields[7]}')
    for name, lines in tables.items():
        (WORK / name).write_text('\n'.join(lines) + '\n')
    empty = WORK / 'empty-train'
    empty.mkdir()
    for name in ('wav.scp', 'utt2spk', 'segments', 'reco2dur'):
        (empty / name).write_text('')
    (WORK / 'checkpoint').mkdir()
    (WORK / 'checkpoint' / CKPT.name).symlink_to(CKPT)
    expected_ckpt = json.loads((BASE / 'locks/direct.json').read_text())['lseend/ami.ckpt']['sha256']
    ckpt_sha = sha(CKPT)
    assert ckpt_sha == expected_ckpt
    conf = TREE / 'conf/spk_onl_conformer_retention_enc_dec_nonautoreg_ami_infer.yaml'
    cfg = hyperpyyaml.load_hyperpyyaml(conf.read_text())                 # = recipes/lseend_official_test_step.py
    cfg['data'].update(train_data_dir=str(empty), val_data_dir=str(WORK))
    cfg['training'].update(n_workers=0, init_ckpt=str(CKPT))
    cfg['log']['log_dir'] = str(RUN / 'logs/model')
    RUN.mkdir(parents=True, exist_ok=False)
    (RUN / 'evaluation.yaml').write_text(yaml.safe_dump(cfg))
    stored_cfg = yaml.safe_load((STORED['A'] / 'evaluation.yaml').read_text())
    differences = []

    def diff(a, b, path=''):
        if isinstance(a, dict) and isinstance(b, dict):
            for key in sorted(set(a) | set(b)):
                diff(a.get(key), b.get(key), f'{path}.{key}')
        elif a != b:
            differences.append(dict(key=path, new=a, stored=b))
    diff(yaml.safe_load((RUN / 'evaluation.yaml').read_text()), stored_cfg)

    def stored_lines(name, keep):
        return [line for line in (STORED['A'] / name).read_text().splitlines() if keep(line)]
    kaldi = dict(segments=stored_lines('segments', lambda l: l.split()[1] == UID) == tables['segments'],
                 utt2spk=stored_lines('utt2spk', lambda l: l.split()[0].rsplit('-', 1)[0] == UID) == tables['utt2spk'],
                 reco2dur=stored_lines('reco2dur', lambda l: l.split()[0] == UID) == tables['reco2dur'])
    result = dict(meeting=UID, split=SPLIT, reason=MEETING_REASON, raw=str(audio), raw_sha256=row['sha256'],
                  raw_format=dict(channels=raw_info.channels, samplerate=raw_info.samplerate, frames=raw_info.frames,
                                  subtype=raw_info.subtype),
                  command=command, pcm_8k_wav_sha256=sha(wav),
                  pcm_8k_equals_stored={k: sha(wav) == v['pcm_8k_wav_sha256'] for k, v in stored.items()},
                  pcm_8k_format=dict(channels=info.channels, samplerate=info.samplerate, frames=info.frames, subtype=info.subtype,
                                     seconds=info.frames / 8000),
                  reference=str(ref), reference_sha256=sha(ref), reference_segments=len(tables['segments']),
                  reference_speakers=sorted({l.split()[1] for l in tables['utt2spk']}),
                  kaldi_lines_equal_to_stored_A=kaldi, checkpoint=str(CKPT), checkpoint_sha256=ckpt_sha,
                  yaml_released_sha256=sha(conf), evaluation_yaml_differences_from_stored_A=differences,
                  ffmpeg=subprocess.run(['ffmpeg', '-version'], capture_output=True, text=True).stdout.splitlines()[0])
    save('prepare.json', result)
    print(json.dumps(result, indent=1))


# ----------------------------------------------------------------------------------------------------------------------- run
def children(pid):
    try:
        return [int(x) for x in Path(f'/proc/{pid}/task/{pid}/children').read_text().split()]
    except OSError:
        return []


def guarded(command, cwd, env, stdout, stderr, sample_maps=True):
    """Run command (nice 10, /usr/bin/time -v) in its own session; poll MemAvailable each 0.5 s and kill the group under 20 GiB.
    Samples /proc/<python>/maps and VmHWM of the python grandchild."""
    timefile = Path(str(stdout) + '.time')
    full = ['nice', '-n', '10', '/usr/bin/time', '-v', '-o', str(timefile), *command]
    started = time.time()
    mapped, hwm, min_avail, stopped = set(), 0, mem_available_kb(), None
    with open(stdout, 'w') as out, open(stderr, 'w') as err:
        proc = subprocess.Popen(full, cwd=cwd, env=env, stdout=out, stderr=err, start_new_session=True)
        while proc.poll() is None:
            avail = mem_available_kb()
            min_avail = min(min_avail, avail)
            if avail < MEM_FLOOR_KB:
                stopped = f'MemAvailable {avail} kB < 20 GiB'
                os.killpg(proc.pid, signal.SIGKILL)
                break
            for pid in children(proc.pid):
                try:
                    if sample_maps:
                        for line in Path(f'/proc/{pid}/maps').read_text().splitlines():
                            fields = line.split(None, 5)
                            if len(fields) == 6 and fields[5].startswith('/'):
                                mapped.add(fields[5])
                    for line in Path(f'/proc/{pid}/status').read_text().splitlines():
                        if line.startswith('VmHWM:'):
                            hwm = max(hwm, int(line.split()[1]))
                except OSError:
                    pass
            time.sleep(0.5)
        returncode = proc.wait()
    ended = time.time()
    timing = timefile.read_text() if timefile.exists() else ''

    def field(name):
        m = re.search(re.escape(name) + r': (.+)', timing)
        return m.group(1).strip() if m else None
    return dict(command=full, cwd=str(cwd), returncode=returncode, stopped_by_memory_guard=stopped,
                started=time.strftime('%Y-%m-%dT%H:%M:%S%z', time.localtime(started)), wall_seconds=ended - started,
                min_mem_available_kb=min_avail, sampled_vmhwm_kb=hwm, max_rss_kb=int(field('Maximum resident set size (kbytes)') or 0),
                time_elapsed=field('Elapsed (wall clock) time (h:mm:ss or m:ss)'), user_seconds=float(field('User time (seconds)') or 0),
                system_seconds=float(field('System time (seconds)') or 0), cpu_percent=field('Percent of CPU this job got'),
                mapped_files=sorted(mapped))


def classify(paths):
    groups = {'new_environment': str(NEW) + '/', 'exported_source': str(SRC) + '/', 'this_run_outputs': str(OUT) + '/',
              'system': ('/usr/', '/lib/', '/lib64/', '/etc/', '/proc/', '/sys/', '/dev/'),
              'env_A': str(OTHERS['A']) + '/', 'env_B': str(OTHERS['B']) + '/', 'overlay_A': str(OTHERS['A_overlay']) + '/',
              'overlay_B': str(OTHERS['B_overlay']) + '/', 'uv_cpython_shared': str(UV_CPYTHON) + '/',
              'stored_tree': str(STORED_TREE) + '/', 'checkpoint': str(CKPT)}
    out = {k: 0 for k in groups}
    out['other'] = []
    for p in paths:
        for k, prefix in groups.items():
            if p.startswith(prefix):
                out[k] += 1
                break
        else:
            out['other'].append(p)
    return out


def child_env():
    env = {k: os.environ[k] for k in ('HOME', 'PATH', 'LANG', 'USER', 'LOGNAME') if k in os.environ}
    env.update(THREAD_ENV)
    env['PYTHONPATH'] = str(NEW / 'lightning-overlay')
    for d in ('matplotlib', 'numba', 'xdg'):
        (CACHE / d).mkdir(parents=True, exist_ok=True)
    if (RUN / 'outputs').exists():   # added after the Lightning run (which used the default /tmp for torch's import-time temp dir)
        (CACHE / 'tmp').mkdir(exist_ok=True)
        env['TMPDIR'] = str(CACHE / 'tmp')
    return env


def run(_):
    if (RUN / 'outputs').exists():
        raise SystemExit('run output exists')
    script = TREE / 'train_dia_fintun_real.py'
    command = [str(NEW / 'bin/python'), '-B', '-v', str(script), '--configs', str(RUN / 'evaluation.yaml'),
               '--test_from_folder', str(WORK / 'checkpoint')]
    stored_command = json.loads((STORED['A'] / 'command.json').read_text())
    load_before = Path('/proc/loadavg').read_text().split()[:3]
    result = guarded(command, RUN, child_env(), RUN / 'stdout.txt', RUN / 'stderr.txt')
    result['loadavg_before'] = load_before
    result['stored_command_A'] = stored_command
    result['differences_from_stored_command'] = ('interpreter = the copy-installed env; source = the exported tree (72/72 files equal '
                                                 'to the stored tree); added interpreter flags -B (no .pyc) and -v (import trace) '
                                                 'only; same evaluation.yaml apart from 3 path keys; same checkpoint file')
    result['cpu_model'] = next((l.split(':', 1)[1].strip() for l in Path('/proc/cpuinfo').read_text().splitlines()
                                if l.startswith('model name')), None)
    result['mapped_by_location'] = classify(result.pop('mapped_files'))
    parse_run_logs(result)
    save('run.json', result)
    print(json.dumps(result, indent=1)[:6000])


def parse_run_logs(result):
    err = (RUN / 'stderr.txt').read_text(errors='replace')
    out = (RUN / 'stdout.txt').read_text(errors='replace')      # Lightning's tqdm bar and the printed metrics go to stdout
    imported = set(re.findall(r"^# code object from '?(/[^'\n]+?)'?$", err, re.M))
    imported |= set(re.findall(r"^# extension module '[^']+' (?:loaded|executed) from '(/[^']+)'", err, re.M))
    imported |= {p for pair in re.findall(r"^# (/\S+) matches (/\S+)$", err, re.M) for p in pair}
    result['imported_files'] = len(imported)
    result['imported_by_location'] = classify(sorted(imported))
    result['imported_other_note'] = ('/tmp/tmp*/_remote_module_non_scriptable.py is generated by torch.distributed.nn at import '
                                     'time in a TemporaryDirectory that torch removes at exit (checked: gone after the run)')
    both = out + '\n' + err
    m = re.findall(r'Testing DataLoader 0: 100%\|[^|]*\| 1/1 \[(\d+):(\d+)<', both)
    result['tqdm_test_loop_seconds'] = [int(a) * 60 + int(b) for a, b in m]
    m = re.findall(r'Testing DataLoader 0: 100%[^\n\r]*?(\d+\.\d+)s/it\]', both)
    result['tqdm_seconds_per_it'] = [float(x) for x in m]
    m = re.search(r"'test/preliminary_DER': (?:tensor\()?([0-9.eE+-]+)", out)
    result['printed_test_preliminary_DER'] = m.group(1) if m else None
    m = re.search(r"(\{'test/diarization_error'.*?\})", out, re.S)
    result['printed_test_metrics'] = m.group(1) if m else None
    result['device_lines'] = [l for l in both.splitlines() if l.startswith(('GPU available', 'TPU available', 'IPU available', 'HPU available'))]
    result['checkpoint_lines'] = [l for l in out.splitlines() if 'checkpoint' in l.lower() or l.endswith('.ckpt')]
    return result


def reparse(_):
    """Re-derive the log fields of run.json from the saved stdout/stderr (no new run)."""
    result = parse_run_logs(load('run.json'))
    save('run.json', result)
    print({k: result[k] for k in ('tqdm_test_loop_seconds', 'tqdm_seconds_per_it', 'printed_test_preliminary_DER', 'imported_by_location')})


# ------------------------------------------------------------------------------------------------------------------- compare
def compare(_):
    sys.path.insert(0, str(TREE))
    import h5py
    import hyperpyyaml
    import io
    import numpy as np
    from contextlib import redirect_stdout
    from metrics import gen_ref                                    # official metrics.py of the exported tree
    from pyannote.metrics.diarization import DiarizationErrorRate
    import metrics
    assert Path(metrics.__file__).resolve() == (TREE / 'metrics.py').resolve()
    produced = RUN / PRED_REL / (UID + '.npy')
    native = np.load(produced, allow_pickle=False)
    assert native.ndim == 2 and native.shape[1] == 4 and np.isfinite(native).all()
    with h5py.File(RUN / (UID + '.h5'), 'w') as dest:              # = recipes/lseend_official_test_step.py (gen_h5_output.py formula)
        dest['T_hat'] = 1 / (1 + np.exp(-native))
    result = dict(meeting=UID, npy=str(produced), npy_sha256=sha(produced), shape=list(native.shape), dtype=str(native.dtype),
                  h5=str(RUN / (UID + '.h5')), h5_sha256=sha(RUN / (UID + '.h5')), stored={})
    for k, d in STORED.items():
        rec = {r['uid']: r for r in json.loads((d / 'recordings.json').read_text())}[UID]
        stored_npy = d / rec['native_npy']
        other = np.load(stored_npy, allow_pickle=False)
        with h5py.File(RUN / (UID + '.h5'), 'r') as a, h5py.File(d / (UID + '.h5'), 'r') as b:
            names = []
            a.visit(lambda n: names.append(n) if isinstance(a[n], h5py.Dataset) else None)
            other_names = []
            b.visit(lambda n: other_names.append(n) if isinstance(b[n], h5py.Dataset) else None)
            h5_datasets_equal = names == other_names and all(np.array_equal(a[n][()], b[n][()]) and a[n].dtype == b[n].dtype for n in names)
        result['stored'][k] = dict(
            npy=str(stored_npy), npy_sha256_file=sha(stored_npy), npy_sha256_record=rec['native_npy_sha256'],
            npy_bytes_identical=sha(produced) == sha(stored_npy) == rec['native_npy_sha256'],
            shape_equal=other.shape == native.shape,
            bit_identical_values=int((other.view('uint32') == native.view('uint32')).sum()) if other.shape == native.shape else None,
            values=int(native.size), max_abs_difference=float(np.abs(other - native).max()) if other.shape == native.shape else None,
            h5_sha256_file=sha(d / (UID + '.h5')), h5_sha256_record=rec['h5_sha256'],
            h5_bytes_identical=sha(RUN / (UID + '.h5')) == sha(d / (UID + '.h5')) == rec['h5_sha256'],
            h5_datasets=names, h5_datasets_identical=h5_datasets_equal)
    cfg = hyperpyyaml.load_hyperpyyaml((RUN / 'evaluation.yaml').read_text())
    assert cfg['data']['val_data_dir'] == str(WORK)
    scores = {}
    for name, hyp_dir in (('new', RUN), ('stored_A', STORED['A']), ('stored_B', STORED['B'])):
        metric = DiarizationErrorRate(collar=0, skip_overlap=False)
        buf = io.StringIO()
        with redirect_stdout(buf):
            gen_ref(cfg, str(hyp_dir), metric, threshold=0.5, median=1)
        comp = {k: float(v) for k, v in metric.accumulated_.items()}
        scores[name] = dict(DER_percent=100 * float(abs(metric)), components=comp, printed=buf.getvalue())
    result['metrics_py_10ms'] = scores
    result['metrics_py_settings'] = 'official metrics.py gen_ref, DiarizationErrorRate(collar=0, skip_overlap=False), threshold 0.5, median 1 (README:35 AMI: no collar, no median filter); reference = 10 ms frames from the Kaldi files, hypothesis = 100 ms frames x10'
    run_result = load('run.json')
    printed = run_result['printed_test_preliminary_DER']
    result['official_run_printed_100ms'] = dict(test_preliminary_DER=printed, percent=100 * float(printed) if printed else None,
                                                source='Lightning test_epoch_end (train/oln_tfm_enc_dec_spk_pit_on_the_fly.py), 100 ms model frames')
    full_log = (ROOT / 'logs/lseend-native-test.log').read_text(errors='replace').splitlines()
    i = full_log.index(UID)
    result['stored_A_full_run_metrics_py_line'] = full_log[i + 1]
    result['fresh_sample_20261128_printed_100ms'] = re.search(
        r"'test/preliminary_DER': ([0-9.]+)", (ROOT / 'outputs/fresh-sample-20261128-1725/lseend.log').read_text(errors='replace')).group(1)
    save('compare.json', result)
    print(json.dumps({k: v for k, v in result.items()}, indent=1, default=str)[:6000])


# ----------------------------------------------------------------------------------------------------------------- streaming
STREAM_CHILD = r'''
import hashlib, json, sys, time
from pathlib import Path
tree, wav, ckpt, out = map(Path, sys.argv[1:5])
sys.path.insert(0, str(tree))
t0 = time.perf_counter()
import hyperpyyaml, numpy as np, torch
from datasets.feature import extract_fbank
from streaming_infer_dia import OnlineConformerRetentionDADiarization, build_streaming_cnn, streaming_predict
import streaming_infer_dia
assert Path(streaming_infer_dia.__file__).resolve() == (tree / 'streaming_infer_dia.py').resolve()
cfg = hyperpyyaml.load_hyperpyyaml((tree / 'conf/spk_onl_conformer_retention_enc_dec_nonautoreg_ami_infer.yaml').read_text())
d = cfg['data']
t1 = time.perf_counter()
net = OnlineConformerRetentionDADiarization(n_speakers=d['num_speakers'], in_size=(2*d['context_recp']+1)*d['feat']['n_mels'],
                                           **cfg['model']['params']).eval()
raw = torch.load(ckpt, map_location='cpu')   # = recipes/lseend_ami.py load_model (prefix strip + the release's key rename)
net.load_state_dict({k.removeprefix('model.').replace('dec.attractor_decoder.layers.', 'dec.layers.'): v for k, v in raw.items()}, strict=True)
cnn = build_streaming_cnn(net, torch.device('cpu'))
t2 = time.perf_counter()
feat = extract_fbank(str(wav), context_size=d['context_recp'], input_transform=d['feat_type'], frame_size=d['feat']['win_length'],
                     frame_shift=d['feat']['hop_length'], subsampling=d['subsampling'])
t3 = time.perf_counter()
with torch.inference_mode():
    stream = streaming_predict(net, cnn, feat, d['max_speakers'] + 2, torch.device('cpu'))
t4 = time.perf_counter()
with torch.inference_mode():
    offline, _, _ = net.test([feat], [len(feat)], d['max_speakers'] + 2)
t5 = time.perf_counter()
logits = stream[:, 1:-1].contiguous().numpy()
np.save(out / 'IS1009a.npy', logits)
off = offline[0][:, 1:-1].contiguous().numpy()
np.save(out / 'IS1009a.offline-model-test.npy', off)
print(json.dumps(dict(torch_threads=torch.get_num_threads(), frames=int(feat.shape[0]), feature_dim=int(feat.shape[1]),
    import_and_yaml_seconds=t1-t0, model_load_seconds=t2-t1, feature_seconds=t3-t2, streaming_seconds=t4-t3,
    offline_model_test_seconds=t5-t4, streaming_ms_per_frame=1000*(t4-t3)/feat.shape[0],
    streaming_vs_offline_max_abs_logit=float(np.abs(logits-off).max()),
    streaming_vs_offline_changed_decisions=int(((logits>0)!=(off>0)).sum()),
    feature_sha256=hashlib.sha256(feat.numpy().tobytes()).hexdigest())))
'''


def streaming(_):
    import numpy as np
    STREAM.mkdir(parents=True, exist_ok=False)
    (STREAM / 'child.py').write_text(STREAM_CHILD)
    wav = WORK / (UID + '.wav')
    command = [str(NEW / 'bin/python'), '-B', str(STREAM / 'child.py'), str(TREE), str(wav), str(CKPT), str(STREAM)]
    result = guarded(command, STREAM, child_env(), STREAM / 'stdout.txt', STREAM / 'stderr.txt')
    result['mapped_by_location'] = classify(result.pop('mapped_files'))
    lines = (STREAM / 'stdout.txt').read_text().strip().splitlines()
    result['child'] = json.loads(lines[-1]) if result['returncode'] == 0 else None
    if result['child']:
        seconds = load('prepare.json')['pcm_8k_format']['seconds']
        c = result['child']
        result['rtf'] = dict(audio_seconds=seconds, streaming_model=c['streaming_seconds'] / seconds,
                             offline_model_test=c['offline_model_test_seconds'] / seconds, features=c['feature_seconds'] / seconds)
        stored_rec = json.loads((STORED_STREAM / 'recording.json').read_text())
        new = np.load(STREAM / 'IS1009a.npy')
        old = np.load(STORED_STREAM / (UID + '.npy'))
        result['stored_streaming'] = dict(
            npy=str(STORED_STREAM / (UID + '.npy')), npy_sha256_record=stored_rec['logits_sha256'],
            npy_bytes_identical=sha(STREAM / 'IS1009a.npy') == sha(STORED_STREAM / (UID + '.npy')) == stored_rec['logits_sha256'],
            feature_sha256_identical=c['feature_sha256'] == stored_rec['feature_sha256'],
            max_abs_difference=float(np.abs(new - old).max()) if new.shape == old.shape else f'shape {new.shape} vs {old.shape}',
            changed_decisions=int(((new > 0) != (old > 0)).sum()) if new.shape == old.shape else None,
            stored_python=json.loads((ROOT / 'outputs/lseend-streaming-test/command.json').read_text())['python'])
    save('streaming.json', result)
    print(json.dumps(result, indent=1)[:5000])


# ------------------------------------------------------------------------------------------------------------------- record
# (file, line, substring the line must contain, fact). Lines are those of the exported tree = the stored tree (source.json).
CITED = [
    ('LS-EEND/conf/spk_onl_conformer_retention_enc_dec_nonautoreg_ami_infer.yaml', None, 'sample_rate: 8000', 'input sampling rate 8 kHz'),
    ('LS-EEND/conf/spk_onl_conformer_retention_enc_dec_nonautoreg_ami_infer.yaml', None, 'max_speakers: 4', 'AMI decoding speaker limit 4'),
    ('LS-EEND/conf/spk_onl_conformer_retention_enc_dec_nonautoreg_ami_infer.yaml', None, 'feat_type: logmel23_cummn', 'features'),
    ('LS-EEND/conf/spk_onl_conformer_retention_enc_dec_nonautoreg_ami_infer.yaml', None, 'subsampling: 10', '100 ms output frames'),
    ('LS-EEND/conf/spk_onl_conformer_retention_enc_dec_nonautoreg_ami_infer.yaml', None, 'val_chunk_size: 100000', 'one chunk up to 100000 output frames'),
    ('LS-EEND/conf/spk_onl_conformer_retention_enc_dec_nonautoreg_ami_infer.yaml', None, 'recurrent_chunk_size: 500', 'retention chunk 500 frames'),
    ('LS-EEND/conf/spk_onl_conformer_retention_enc_dec_nonautoreg_ami_infer.yaml', None, 'conv_delay: 9', '9-frame look-ahead conv'),
    ('LS-EEND/datasets/feature.py', None, 'fft_size = 1 << (frame_size-1).bit_length()', 'FFT size 256 from the 200-sample window'),
    ('LS-EEND/datasets/feature.py', None, "elif transform_type == 'logmel23_cummn':", '23 log-mel + cumulative mean normalisation'),
    ('LS-EEND/datasets/feature.py', None, 'cummean = cumsum / idx[:, None]', 'causal cumulative mean'),
    ('LS-EEND/datasets/kaldi_data.py', None, 'data, samplerate = sf.read(wav_rxfilename, start=start, stop=end)', 'reads the file as is, no resampling'),
    ('LS-EEND/datasets/diarization_dataset_on_the_fly.py', None, 'data_len = int(self.data.reco2dur[rec] * rate / frame_shift)', 'frame count from reco2dur'),
    ('LS-EEND/datasets/diarization_dataset_on_the_fly.py', None, 'data_len = int(data_len / self.subsampling)', 'last partial 100 ms frame dropped'),
    ('LS-EEND/nnet/model/onl_conformer_retention_enc_1dcnn_tfm_retention_enc_linear_non_autoreg_pos_enc_l2norm_emb_loss_mask.py', None,
     'self.cnn = nn.Conv1d(n_units, n_units, kernel_size=2 * conv_delay + 1, padding=conv_delay)', 'symmetric conv: conv_delay future frames'),
    ('LS-EEND/nnet/model/onl_conformer_retention_enc_1dcnn_tfm_retention_enc_linear_non_autoreg_pos_enc_l2norm_emb_loss_mask.py', None,
     'pad_seqlen = math.ceil(seq_len / self.recurrent_chunk_size) * self.recurrent_chunk_size', 'padding to the retention chunk'),
    ('LS-EEND/train/oln_tfm_enc_dec_spk_pit_on_the_fly.py', None, 'preds, embs, attractors = self.model.test(feats, clip_lengths, self.max_spks + 2)', 'max_speakers + 2 attractors'),
    ('LS-EEND/train/oln_tfm_enc_dec_spk_pit_on_the_fly.py', None, 'preds = [torch.cat([p[label_delay:, 1:-1]', 'saved logits = columns 1..max_speakers'),
    ('LS-EEND/train/oln_tfm_enc_dec_spk_pit_on_the_fly.py', None, '"test/preliminary_DER": stats_avg[\'DER\']', '100 ms DER printed by the test step'),
    ('LS-EEND/visualize/gen_h5_output.py', None, 'pred = 1 / (1 + np.exp(-pred))', 'h5 T_hat = sigmoid(logits)'),
    ('LS-EEND/metrics.py', None, "pred = torch.where(torch.from_numpy(data['T_hat'][:]).float() > threshold, 1, 0)", 'threshold'),
    ('LS-EEND/metrics.py', None, 'pred = medfilt(pred, (median, 1))', 'median filter (only if median > 1)'),
    ('LS-EEND/metrics.py', None, 'hypothesis[Segment(s*subsampling, e*subsampling)] = str(spkid)', 'hypothesis at 100 ms x10, reference at 10 ms'),
    ('LS-EEND/metrics.py', None, 'metric = DiarizationErrorRate(collar=50)', '__main__ default collar (not the AMI setting)'),
    ('LS-EEND/train/utils/make_rttm.py', None, 'def make_rttm(rec, pred, frame_shift=80, threshold=0.5, median=11, subsampling=10, sampling_rate=8000):', 'RTTM writer defaults'),
    ('LS-EEND/streaming_infer_dia.py', None, 'for t in range(T):', 'frame-by-frame streaming loop'),
    ('LS-EEND/streaming_infer_dia.py', None, 'for _ in range(model.delay):', 'flush of conv_delay frames'),
    ('LS-EEND/streaming_infer_dia.py', None, 'stream_pred = torch.sigmoid(preds[:, 1:]).detach().cpu().float()', 'streaming RTTM uses columns 1..'),
    ('LS-EEND/train_dia_fintun_real.py', None, 'os.environ["OMP_NUM_THREADS"] = str(temp_args.OMP_NUM_THREADS)', 'entry point forces OMP threads (default 1)'),
    ('LS-EEND/README.md', None, 'no collar tolerance and no median filtering are used', 'AMI scoring setting'),
    ('LS-EEND/README.md', None, 'down-sampled to 8 kHz', '8 kHz statement (no tool named)'),
]


def stored_timing(split):
    """Per-meeting seconds of a stored Lightning run from the preds/*.npy mtimes in wav.scp order (first meeting has no start)."""
    d = ROOT / f'outputs/lseend-native-{split}'
    order = [line.split()[0] for line in (d / 'wav.scp').read_text().splitlines()]
    dur = {l.split()[0]: float(l.split()[1]) for l in (d / 'reco2dur').read_text().splitlines()}
    rec = {r['uid']: r for r in json.loads((d / 'recordings.json').read_text())}
    mt = {u: (d / rec[u]['native_npy']).stat().st_mtime for u in order}
    rows = []
    for prev, cur in zip(order, order[1:]):
        s = mt[cur] - mt[prev]
        rows.append(dict(uid=cur, audio_seconds=dur[cur], seconds=round(s, 2), rtf=round(s / dur[cur], 4),
                         frames_100ms=rec[cur]['native_shape'][0]))
    longest = max(rows, key=lambda r: r['audio_seconds'])
    return dict(run=str(d), method='difference of consecutive preds/*.npy mtimes (data loading + features + model + test-step '
                'metrics; excludes start-up); approximate', total_audio_seconds=sum(dur.values()), meetings=len(order),
                min_audio_seconds=min(dur.values()), max_audio_seconds=max(dur.values()), per_meeting=rows, longest=longest,
                rtf_range=[min(r['rtf'] for r in rows), max(r['rtf'] for r in rows)])


def record(_):
    cited = []
    for path, _, needle, fact in CITED:
        lines = (SRC / path).read_text().splitlines()
        hits = [i + 1 for i, l in enumerate(lines) if needle in l]
        assert hits, (path, needle)
        cited.append(dict(file=path, lines=hits, text=needle, fact=fact))
    eq = json.loads((BASE / 'evidence/inputs/lseend-unmodified-release-equivalence-full.json').read_text())
    verdict = json.loads((BASE / 'audit/trackb-review-lseend-20261130/VERDICT.json').read_text())
    backend = json.loads((BASE / 'evidence/inputs/lseend-ami-backend-control.json').read_text())
    stream_test = json.loads((BASE / 'evidence/inputs/lseend-streaming-test.json').read_text())
    stream_dev = json.loads((BASE / 'evidence/inputs/lseend-streaming-dev.json').read_text())
    tmax = {s: json.loads((BASE / f'evidence/inputs/lseend-training-max-{s}.json').read_text()) for s in ('test', 'dev')}
    limit = json.loads((BASE / 'evidence/inputs/lseend-speaker-limit.json').read_text())
    sdir = ROOT / 'outputs/lseend-streaming-test'
    smt = sorted((p.stat().st_mtime, p.name) for p in sdir.iterdir() if p.is_dir())
    s_start = (sdir / 'command.json').stat().st_mtime
    timing = {s: stored_timing(s) for s in ('test', 'dev')}
    for s in ('test', 'dev'):
        e = eq['splits'][s]
        timing[s]['unmodified_release_full_split_cpu'] = dict(
            elapsed_seconds=e['elapsed_seconds'], peak_rss_kb=e['peak_rss_kb'],
            rtf_including_startup=e['elapsed_seconds'] / timing[s]['total_audio_seconds'],
            source='evidence/inputs/lseend-unmodified-release-equivalence-full.json (OMP_NUM_THREADS=1, CPU)')
        timing[s]['trackb_reviewer_rerun_max_rss_kb'] = verdict['unmodified_release_rerun'][s]['max_rss_kb']
    result = dict(
        created=time.strftime('%Y-%m-%dT%H:%M:%S%z'),
        scope='PHASE 4 item 4 (PROTOCOL.md "Registered 2026-11-30 22:15 KST"): LS-EEND research execution path. One AMI meeting on '
              'CPU in a copy-installed environment, compared with the stored outputs; no full re-evaluation. Track B label '
              'unchanged: OFFICIAL IMPLEMENTATION - VERIFIED, RESULT MISMATCH (metrics.py 10 ms 21.213 / 21.568 vs paper 20.76 / '
              '20.97; the same run prints 100 ms 20.736 / 21.051; reported side by side, neither chosen).',
        script=str(Path(__file__).resolve()), script_sha256=sha(Path(__file__)),
        env_script=str(BASE / 'recipes/lseend_research_20261130_env.sh'), env_script_sha256=sha(BASE / 'recipes/lseend_research_20261130_env.sh'),
        steps={name: load(name + '.json') for name in ('env-check', 'source', 'prepare', 'run', 'compare', 'streaming', 'env-check-after-runs')
               if (OUT / (name + '.json')).exists()},
        interface=dict(
            cited_lines=cited,
            input='8 kHz mono PCM read as is by soundfile (no resampling in the release; README: "down-sampled to 8 kHz", tool not '
                  'named). Here: ffmpeg 6.1.1 aresample=8000:resampler=soxr, pcm_s16le from the 16 kHz AMI Mix-Headset WAV '
                  '(the stored runs\' conversion; judgment-dependent, Strict blocker 1). Features: STFT 200-sample (25 ms) Hann '
                  'window, FFT 256, hop 80 (10 ms), center=True; |X|^2 x 23 mel (librosa, sr 8000); log10; cumulative mean '
                  'normalisation (causal); splice +-7 frames (345 dims); subsample x10 -> 100 ms model frames.',
            output='Lightning test step saves logits (T, max_speakers) float32 per meeting at 100 ms frames (columns 1..max_speakers '
                   'of the max_speakers+2 attractor scores; column 0 and the last are dropped). h5 T_hat = sigmoid(logits) '
                   '(visualize/gen_h5_output.py formula; written by our runner because the release script hard-codes author paths). '
                   'Decisions: T_hat > 0.5; median filter medfilt(median,1) only when median > 1: AMI uses none (README), '
                   'metrics.py __main__ default 11 and collar 50 are not the AMI setting. RTTM: train/utils/make_rttm.py (threshold '
                   '0.5, median default 11, 100 ms resolution) is called only by streaming_infer_dia.py; the Lightning path writes no '
                   'RTTM (the research benchmark converts h5 itself: research_baseline/lseend_to_rttm.py).',
            processing='Offline (Lightning test, the scored path): the whole meeting is one chunk (val_chunk_size 100000 frames = '
                       '10000 s > any AMI meeting); encoder and decoder run in parallel over the sequence with chunkwise retention '
                       '(recurrent_chunk_size 500 frames), sequence padded to a multiple of 500; a symmetric Conv1d (kernel 19, '
                       'conv_delay 9) gives 0.9 s look-ahead, splice +70 ms. Streaming (streaming_infer_dia.py): the same weights '
                       'frame by frame with retention states and a 19-frame conv buffer; outputs lag 9 frames (0.9 s), flushed '
                       'with 9 zero frames; equivalent up to float rounding (stored full runs: 14 of 326,232 test and 18 of '
                       '348,011 dev decisions differ; DER 21.2146 vs 21.2126 test, 21.5666 vs 21.5680 dev).',
            max_speakers=dict(release_ami_infer_yaml=4, paper_table_ii_ami_train_max=5, status='CONFLICTING (unresolved; release '
                              'value kept for every reported number)',
                              effect='max_speakers + 2 attractors are decoded; changing 4 -> 5 changes the shared heads too '
                                     f'(IS1008a: max |logit diff| {limit["shared_heads_max_logit_difference"]:.3f}, '
                                     f'{limit["shared_heads_changed_decisions"]} changed decisions, 5th head never active)',
                              five_speaker_control_DER=dict(test=tmax['test']['scores']['standard']['DER_percent'],
                                                            dev=tmax['dev']['scores']['standard']['DER_percent']),
                              note='diagnostic only; not adopted. AMI eval/dev meetings have 3-4 speakers (Table II).'),
            streaming_stored=dict(test=dict(DER=stream_test['DER_percent'], lightning=stream_test['lightning_DER'],
                                            changed=stream_test['changes_on_common_frames'], frames=stream_test['common_frames']),
                                  dev=dict(DER=stream_dev['DER_percent'], lightning=stream_dev['lightning_DER'],
                                           changed=stream_dev['changes_on_common_frames'], frames=stream_dev['common_frames']),
                                  approx_full_test_split_seconds=smt[-1][0] - s_start,
                                  approx_rtf=(smt[-1][0] - s_start) / timing['test']['total_audio_seconds'],
                                  timing_method='output folder mtimes, includes ffmpeg, features and per-meeting scoring; thread count not recorded'),
        ),
        long_recording=dict(
            one_pass='Each AMI meeting (838.8-2972.3 s eval, dev similar) is decoded in one pass (one chunk) by the scored path.',
            timing=timing,
            gpu=dict(official_environment='torch 1.13.0+cpu (README: CPU PyTorch 1.13.0); no CUDA build in the official environments, '
                                          'so no GPU RTF exists for the official path',
                     backend_control=dict(record='evidence/inputs/lseend-ami-backend-control.json', recording=backend['recording'],
                                          torch=backend['runtimes']['cuda']['torch'], env=backend['runtimes']['cuda']['python'],
                                          peak_cuda_allocated_bytes=backend['runtimes']['cuda']['peak_cuda_allocated'],
                                          max_abs_logit_difference=backend['runtimes']['cuda']['max_absolute_logit_difference'],
                                          changed_decisions=backend['runtimes']['cuda']['changed_decisions'],
                                          timing='not recorded', note='non-official environment (torch 2.8 cu128); diagnostic only'),
                     this_check='CPU only by rule; no GPU run'),
        ),
    )
    st = result['steps']
    env1, env2, cmp_, run_, strm = st['env-check'], st['env-check-after-runs'], st['compare'], st['run'], st['streaming']
    result['summary'] = dict(
        inode_separation=dict(independent_before_runs=env1['independent'], independent_after_runs=env2['independent'],
                              shared_inodes={k: v['count'] for k, v in env1['shared_inodes_with'].items()},
                              regular_files=env1['regular_files'], files_with_nlink_gt_1=env1['regular_files_with_nlink_gt_1'],
                              base_interpreter='copied into the environment (byte-equal to the uv CPython 3.10.22 that A and B '
                                               'share; 4080/4080 files equal); not shared',
                              offline_from_uv_cache=not env1['network_downloads'], freeze_equals_lock=env1['freeze_equals_lock'],
                              overlay_freeze_equals_lock=env1['overlay_freeze_equals_lock'],
                              entries_unchanged_by_runs=env1['entries'] == env2['entries']),
        bit_identity={k: dict(npy=v['npy_bytes_identical'], h5=v['h5_bytes_identical'], values=f"{v['bit_identical_values']}/{v['values']}")
                      for k, v in cmp_['stored'].items()},
        streaming_bit_identity_with_stored=strm['stored_streaming']['npy_bytes_identical'],
        der_IS1009a=dict(metrics_py_10ms_percent=cmp_['metrics_py_10ms']['new']['DER_percent'],
                         stored_A_metrics_py_10ms_percent=cmp_['metrics_py_10ms']['stored_A']['DER_percent'],
                         official_printed_100ms_percent=cmp_['official_run_printed_100ms']['percent']),
        cpu_run_IS1009a=dict(audio_seconds=st['prepare']['pcm_8k_format']['seconds'], wall_seconds_whole_process=run_['wall_seconds'],
                             lightning_test_loop_seconds=run_['tqdm_seconds_per_it'][-1], peak_rss_kb=run_['max_rss_kb'],
                             rtf_whole_process=run_['wall_seconds'] / st['prepare']['pcm_8k_format']['seconds'],
                             rtf_test_loop=run_['tqdm_seconds_per_it'][-1] / st['prepare']['pcm_8k_format']['seconds'],
                             threads=1, cpu=run_['cpu_model']),
        cpu_streaming_IS1009a=dict(streaming_ms_per_100ms_frame=strm['child']['streaming_ms_per_frame'], rtf=strm['rtf'],
                                   peak_rss_kb=strm['max_rss_kb']),
    )
    result['limitations'] = [
        'One meeting (IS1009a, the shortest eval meeting) was re-run; long-recording memory/time come from the stored full-split '
        'runs (process peaks, not per-meeting peaks).',
        'The 8 kHz conversion (ffmpeg soxr) is ours; the authors\' tool is unknown (Strict blocker 1, judgment-dependent input). '
        'Bit identity here shows repeatability of our pipeline, not equality with the authors\' input.',
        'max_speakers 4 (release) vs 5 (paper Table II rule): CONFLICTING; 4 kept. Changing it changes the shared heads.',
        'Scorer resolution unresolved: metrics.py 10 ms gives the MISMATCH; the test step prints 100 ms values close to the paper; '
        'both reported, neither chosen.',
        'Timing is one thread (the entry point forces OMP_NUM_THREADS=1) on a shared host (a DiCoW GPU decode used one core); no '
        'GPU timing exists for the official CPU-only environment (torch 1.13.0+cpu).',
        'Offline (Lightning) path: one chunk of at most val_chunk_size 100000 frames (10000 s); a longer recording would be split '
        'into chunks that test_step saves under the same file name (last chunk overwrites), so the offline path as released is '
        'valid only up to 10000 s per recording (code reading, not tested). The streaming path has no such limit.',
        'streaming_infer_dia.py writes RTTM from sigmoid(preds[:, 1:]) (keeps the extra last attractor column) with make_rttm '
        'median 11 by default; the scored path uses columns 1..max_speakers and no median filter for AMI.',
        'The base interpreter was copied, so nothing is shared by inode; uv wrote two interpreter-info entries into its own cache '
        '(~/.cache/uv/interpreter-v6) while querying the copied interpreter.',
    ]
    result['research_use'] = (
        'Usable as a research baseline for AMI-style 8 kHz diarization under a disclosed protocol: the released ami.ckpt with the '
        'release code and the pinned environment gives byte-identical outputs in three installations (A, B, and this copy '
        'install sharing no files). Run it as the stored runs did: 8 kHz mono PCM, the released AMI infer YAML (max_speakers 4), '
        'train_dia_fintun_real.py --configs <yaml> --test_from_folder <dir with ami.ckpt> on CPU (one thread, RTF about 0.02), '
        'h5 = sigmoid(logits), decision > 0.5, no median filter, no collar, scored with metrics.py gen_ref at 10 ms (100 ms '
        'test-step value reported alongside). For streaming claims use streaming_infer_dia.streaming_predict (equivalent '
        'decisions up to rounding, RTF about 0.05 on one thread) and take columns 1..max_speakers. Never report it as a '
        'reproduction of Table VII.')
    RECORD.write_text(json.dumps(result, indent=1, sort_keys=True) + '\n')
    print(RECORD, sha(RECORD))


STEPS = {'env-check': env_check, 'source': source, 'prepare': prepare, 'run': run, 'reparse': reparse, 'compare': compare,
         'streaming': streaming, 'record': record}

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('step', choices=list(STEPS))
    STEPS[parser.parse_args().step](None)
