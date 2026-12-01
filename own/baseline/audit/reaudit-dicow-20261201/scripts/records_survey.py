"""Re-audit 2026-12-01: independent read of the official records of the 8 changed DiCoW conditions (A/B record, tree record,
DiariZen driver record, launcher record), per installation, without the verdict code. Writes only to argv[1].

Checks per installation: the record's run/installation; env and tree are exactly the registered pristine pair
(a: dicow-official-torch270 + src/ts-asr-pristine-4f100c039dd1; b: the -b pair); the interpreter in the tree record and in the first
line of decode.log is that env's python; main.py of that tree; the decode command uses the condition's registered manifest
(tools/dicow_runs.reference_path) and, for DiariZen, the cut set inside that installation's own driver attempt; timing order
driver -> decode -> launcher; the queue window (registered 2026-11-30 10:11 KST, before any run).
"""
import gzip
import hashlib
import json
from datetime import datetime, timezone, timedelta
from pathlib import Path
import sys

base = Path(__file__).resolve().parents[3]
root = (base/'.artifacts').resolve()
KST = timezone(timedelta(hours=9))
sys.path.insert(0, str(base/'tools'))
from dicow_runs import conditions, reference_path  # noqa: E402  (registered table, read-only)

RUNS = {'lsmix-3': 'LibriSpeechMix 3 speakers', 'libri2-both': 'Libri2Mix both', 'libri2-clean': 'Libri2Mix clean', 'libri3-clean': 'Libri3Mix clean'}
INST = {'a': ('dicow-official-torch270', 'src/ts-asr-pristine-4f100c039dd1', 'diarizen-gpu'),
        'b': ('dicow-official-torch270-b', 'src/ts-asr-pristine-4f100c039dd1-b', 'diarizen-independent')}
REGISTERED = datetime(2026, 11, 30, 10, 11, tzinfo=KST).timestamp()


def sha(path):
    with open(path, 'rb') as s:
        return hashlib.file_digest(s, 'sha256').hexdigest()


def kst(t):
    return datetime.fromtimestamp(t, KST).strftime('%Y-%m-%d %H:%M:%S') if isinstance(t, (int, float)) else None


def load(rel):
    p = base/rel
    return json.loads(p.read_bytes()) if p.is_file() else None


out, problems = {}, []
for split, dataset in RUNS.items():
    spec = [c for c in conditions if c[1] == split]
    assert len(spec) == 1 and spec[0][0] == dataset
    _, _, n_cuts, paper_oracle, paper_diar, stem = spec[0]
    manifest = str(reference_path(stem))
    for turns, paper in (('oracle', paper_oracle), ('diar-direct', paper_diar)):
        run = f'dicow-{split}-{turns}-ctc-native'
        diar = turns != 'oracle'
        entry = dict(dataset=dataset, paper_registered=paper, manifest=manifest, manifest_sha256=sha(manifest), cuts_registered=n_cuts)
        for side, (env, tree, denv) in INST.items():
            sfx = '-b' if side == 'b' else ''
            R = load(f'evidence/inputs/dicow-official-full{sfx}-{run}.json')
            T = load(f'evidence/inputs/dicow-official-tree-condition-{side}-{run}.json')
            L = load(f'evidence/inputs/dicow-launcher-batch{sfx}-{run}.json')
            D = load(f'evidence/inputs/dicow-official-diarizen-driver{sfx}-{run}.json') if diar else {}
            p = lambda ok, text: ok or problems.append(f'{run} {side}: {text}')
            if not all(x is not None for x in (R, T, L, D)):
                p(False, 'record missing')
                continue
            python, main = f'{root}/env/{env}/bin/python', f'{root}/{tree}/src/main.py'
            p(R['run'] == run and R['installation'] == side and R['official_env'] == env and R['official_tree'] == tree, 'A/B record installation')
            p(T['official_env'] == env and T['official_tree'] == tree and T['official_python'] == python, 'tree record installation')
            cmd = T['official_command']
            p(cmd[0] == python and cmd[1] == main, 'decode command interpreter/main.py')
            p(cmd[2] == '+decode=dicow_v3_beam_joint' + ('_diar' if diar else ''), 'decode config')
            p(f'data.eval_cutsets=[{manifest}]' in cmd and T['manifest'] == manifest and T['manifest_sha256'] == entry['manifest_sha256'], 'reference manifest')
            attempt = Path(T['official_attempt'])
            first = (attempt/'decode.log').open(errors='replace').readline().rstrip('\n')
            p(first == 'COMMAND ' + json.dumps(cmd), 'decode.log first line')
            p((attempt/'command.json').is_file() and json.loads((attempt/'command.json').read_bytes()) == cmd, 'command.json')
            asw = Path(T['official_all_session_wer'])
            p(sha(asw) == T['official_all_session_wer_sha256'], 'all_session_wer.csv hash')
            rec = dict(env=env, tree=tree, python=python, attempt=str(attempt), decode_started=kst(T.get('started_unix')),
                       decode_finished=kst(T.get('finished_unix')), tcp_errors=R['tcp_errors'], tcp_length=R['tcp_length'],
                       tcpWER_percent=R['tcpWER_percent'], all_session_wer=str(asw), all_session_wer_sha256=T['official_all_session_wer_sha256'],
                       tree_files_equal_commit_blobs=T.get('official_tree_files_equal_commit_blobs'), returncode=T.get('returncode'))
            p(T.get('started_unix', 0) > REGISTERED, 'decode started before the 2026-11-30 10:11 registration')
            if diar:
                dattempt = Path(D['attempt'])
                seg = D['diar_manifest']
                p(D['installation'] == side and D['diarizen_env'] == denv and D['official_tree'] == tree and D['model'] == 'BUT-FIT/diarizen-wavlm-large-s80-md', 'driver installation')
                p(D['driver_command'][0] == f'{root}/env/{denv}/bin/python' and D['driver_command'][1] == f'{root}/{tree}/utils/diarizen_diar.py', 'driver command')
                p(D['manifest'] == manifest and f'--input_cutset={manifest}' in D['driver_command'], 'driver input = registered manifest')
                p(Path(seg).parent == dattempt and sha(seg) == D['diar_manifest_sha256'] == T['diarization_manifest_sha256'], 'driver cut set')
                p(f'data.eval_diar_cutsets=[{seg}]' in cmd, 'decode reads the driver cut set')
                p(D.get('started_unix', 0) > REGISTERED and D['started_unix'] < T['started_unix'], 'driver timing')
                rttm = sorted((dattempt/'rttm').glob('*.rttm'))
                mt = [f.stat().st_mtime for f in rttm]
                p(len(rttm) == n_cuts and min(mt) >= D['started_unix'], 'driver RTTMs')
                env_note = None
                envfile = dattempt/'command.json'
                rec.update(driver_attempt=str(dattempt), driver_started=kst(D.get('started_unix')), driver_finished=D.get('finished'),
                           driver_rttm_count=len(rttm), driver_rttm_mtime_span=[kst(min(mt)), kst(max(mt))], driver_failed_cut_lines=D.get('failed_cut_lines'),
                           driver_env=denv, driver_cutset=seg, driver_cutset_sha256=D['diar_manifest_sha256'],
                           driver_attempts_in_folder=sorted(x.name for x in dattempt.parent.iterdir()))
            rec.update(launcher_items=L.get('items'), launcher_odd=L.get('odd'), launcher_needed=L.get('needed'), launcher_passed=L.get('passed'),
                       launcher_started=kst(L.get('started_unix')), launcher_note=L.get('note'))
            p(L['run'] == run and L['installation'] == side and L.get('started_unix', 0) >= T['finished_unix'], 'launcher record order')
            rec['decode_attempts_in_folder'] = sorted(x.name for x in attempt.parent.iterdir())
            entry[side] = rec
        out[run] = entry
Path(sys.argv[1]).write_text(json.dumps(dict(problems=problems, runs=out), indent=1) + '\n')
print('problems:', problems)
for run, e in out.items():
    for side in 'ab':
        r = e.get(side, {})
        print(run, side, r.get('tcpWER_percent'), r.get('decode_started'), '->', r.get('decode_finished'), 'items', r.get('launcher_items'),
              'odd', r.get('launcher_odd'), 'attempts', r.get('decode_attempts_in_folder'), 'driver', r.get('driver_started'), r.get('driver_finished'),
              r.get('driver_attempts_in_folder'))
