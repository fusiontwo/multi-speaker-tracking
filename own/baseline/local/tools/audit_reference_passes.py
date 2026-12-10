"""Reconcile the 20 accepted units in the 23:07 snapshot with both raw executions."""
from collections import Counter, defaultdict
import csv
from functools import lru_cache
import hashlib
import io
import json
from pathlib import Path
import subprocess

from diarization_score_files import community_score_file, diarizen_score_file, verify_nemo_logged_score

base = Path(__file__).resolve().parents[2]
root = (base/'.artifacts').resolve()
evidence = base/'evidence'
inputs = evidence/'inputs'
keys = ('model','checkpoint','dataset','condition')
reference = '7ba80e35e'
reset = '6a920466655a324a0910a4343e3eadd996dc3ede'


def git(*args):
    return subprocess.check_output(['git','-C',base,*args],text=True).strip()


def read(path):
    return json.loads(path.read_bytes())


@lru_cache(maxsize=None)
def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def rostersign(index):
    return hashlib.sha256(json.dumps(index,sort_keys=True).encode()).hexdigest()


def units(rows, accepted_only=True):
    grouped = defaultdict(dict)
    for row in rows:
        group = grouped[tuple(row[k] for k in keys)]
        assert row['metric'] not in group
        group[row['metric']] = row
    return {key:r for key,r in grouped.items() if not accepted_only or all(m['status']=='FULLY_REPRODUCED' for m in r.values())}


def main():
    backup = read(evidence/'backup.json')
    assert Path(backup['original_root'])==base and Path(backup['external_store'])!=root
    assert not root.is_relative_to(Path(backup['backup_root']))
    assert git('rev-parse',reset+'^')==backup['original_HEAD']
    git('merge-base','--is-ancestor',reset,reference)
    since = int(git('show','-s','--format=%ct',reset))
    results_path = git('rev-parse','--show-prefix')+'evidence/results.csv'
    raw = git('show',reference+':'+results_path)
    old = units(csv.DictReader(io.StringIO(raw)))
    with (evidence/'results.csv').open() as stream:
        current = units(csv.DictReader(stream),accepted_only=False)
    assert len(old)==20 and old.keys()<=current.keys()
    dz_pairs = {}
    for path in inputs.glob('diarizen*pair.json'):
        doc = read(path)
        if 'meetings' in doc:
            dz_pairs[tuple(r['name'] for r in doc['runs'])] = (path,doc)
    launchers = read(inputs/'diarizen-original-commands.json')
    results = []
    for key, metrics in old.items():
        model = key[0]
        row = next(iter(metrics.values()))
        paths = [root/'outputs'/row[k] for k in ('evidence','independent')]
        assert not paths[0].samefile(paths[1])
        paired = []
        names = tuple(p.name for p in paths)
        if model=='diarizen':
            proof,doc = dz_pairs[names]
        elif model=='nemotron':
            proof = inputs/(names[0]+'-repeat-frames.json')
            doc = read(proof)
            assert [doc['primary'],doc['repeat']]==list(names)
        else:
            assert model=='community'
            proof = inputs/('community-aishell4-pair.json' if names[0].endswith('aishell4') else names[1]+'.json')
            doc = read(proof)
        roster = []
        hyp_paths = []
        for i,folder in enumerate(paths):
            name = folder.name
            index, files = {},{}
            command = folder/'command.json'
            argv = read(command) if command.exists() else launchers[name]['argv']
            assert str(argv[0]).startswith(str(root/'env')+'/')
            env = Path(argv[0]).parent.parent
            lock = evidence/'environments'/(env.name+'.txt')
            assert (env/'pyvenv.cfg').is_file() and lock.is_file()
            if model=='diarizen':
                role = doc['runs'][i]
                assert name==role['name'] and env.name==role['environment']
                logs = {root/'logs'/f:h for f,h in role['raw_inference_log_sha256'].items()}
                actual_audio = {}
                for log in logs:
                    for line in log.read_text(errors='replace').splitlines():
                        if line.startswith('inference '):
                            _,uid,wave=line.split(maxsplit=2)
                            actual_audio[uid]=Path(wave)
                for r in read(folder/'recordings.json'):
                    uid=r['uri']
                    assert sha(actual_audio[uid].resolve())==r['input_sha256']==doc['meetings'][uid]['input_sha256']
                    files[uid] = folder/(uid+'.rttm')
                    assert sha(files[uid])==doc['meetings'][uid][name]['rttm_sha256']==r['output_sha256']
                    index[uid]=r['input_sha256']
                assert set(actual_audio)==set(index)
                score = diarizen_score_file(folder,argv[3],base)
                assert sha(score)==role['score_sha256']
            elif model=='community':
                score = community_score_file(folder)
                assert read(folder/'protocol.json')['python']==argv[0]
                log=root/'logs'/(name+'.log')
                logs={log:sha(log)}
                for r in read(folder/'recordings.json'):
                    uid=r['uri']
                    files[uid]=folder/r['observation_file']
                    assert sha(files[uid])==r['output_sha256']
                    assert sha(Path(r['source']).resolve())==r['input_sha256']
                    index[uid]=r['input_sha256']
            else:
                score=folder/'score.json'
                native=read(inputs/(name+'-native-score.json'))
                log,=(p for p in (root/'logs').glob(name+'*.log') if sha(p)==native['raw_inference_log_sha256'])
                logs={log:sha(log)}
                verify_nemo_logged_score(folder,log.read_text(errors='replace'))
                for rawline in (folder/'audio.jsonl').read_bytes().splitlines():
                    rec=json.loads(rawline)
                    wav=Path(rec['audio_filepath'])
                    uid=wav.stem
                    assert uid not in index
                    index[uid]=(sha(wav.resolve()),sha(Path(rec['rttm_filepath']).resolve()))
                for pair in doc['rows']:
                    uid=pair['uid']
                    files[uid]=folder/'rttm'/(uid+'.rttm')
                    assert sha(files[uid])==pair['rttm_sha256'][i]
                assert files.keys()==index.keys() and len(files)==doc['recordings']
            assert logs and all(p.stat().st_mtime>=since and sha(p)==h for p,h in logs.items())
            assert all(p.stat().st_mtime>=since for p in files.values())
            roster.append(index)
            hyp_paths.append(files)
            paired.append(dict(run=name,command=argv,command_source=str(command.relative_to(root)) if command.exists()
                               else 'evidence/inputs/diarizen-original-commands.json',environment=env.name,
                               environment_sha256=sha(lock),score_file=score.name,score_sha256=sha(score),
                               logs={p.name:h for p,h in logs.items()},raw_records=len(index),
                               raw_input_roster_sha256=rostersign(index)))
        assert roster[0] and roster[0]==roster[1] and paired[0]['environment']!=paired[1]['environment']
        assert all(not path.samefile(hyp_paths[1][uid]) for uid,path in hyp_paths[0].items())
        for metric, r in metrics.items():
            now=current[key][metric]
            for field in ('observed','independent_observed','published','absolute_tolerance'):
                assert float(r[field])==float(now[field])
            assert all(abs(float(r[field])-float(r['published']))<=float(r['absolute_tolerance']) for field in ('observed','independent_observed'))
        results.append(dict(zip(keys,key), metrics=list(metrics), pair_evidence=proof.name,pair_sha256=sha(proof),runs=paired))
    result=dict(original_head=backup['original_HEAD'],reset_commit=reset,reference_commit=git('rev-parse',reference),
                reference_results_blob=git('rev-parse',reference+':'+results_path),backup_record_sha256=sha(evidence/'backup.json'),
                raw_execution_root=str(root),accepted_units=len(results),by_model=Counter(r['model'] for r in results),units=results)
    (inputs/'reference-20-raw-executions.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result['by_model'])


if __name__=='__main__':
    main()
