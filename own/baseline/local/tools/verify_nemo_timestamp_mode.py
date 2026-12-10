"""Regenerate the timestamp branches from both raw NeMo runs and check the original RTTM bytes."""
import argparse
import fcntl
import hashlib
import io
import json
from pathlib import Path
import subprocess

import torch
from omegaconf import OmegaConf
from nemo.collections.asr.parts.utils import speaker_utils, vad_utils
from nemo_postprocessing_mode import logged_bypass


BASE = Path(__file__).resolve().parents[1]
ROOT = (BASE/'.artifacts').resolve()
INPUTS = BASE/'evidence/inputs'
REVISION = '9b3fd8024303b2605990f4d07b86a43c204e32bb'


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def controls():
    example = torch.tensor([0., .8, .5, .2, 0.]).reshape(1,5,1)
    settings = OmegaConf.structured(vad_utils.PostProcessingParams(min_duration_on=.1))
    manifest = {'control': {'offset':0.}}
    actual = {}
    for log in ('\rBinarization: 100%|', '\nPost-processing: 100%|'):
        bypass = logged_bypass(log)
        timestamps, = vad_utils.predlist_to_timestamps([example],manifest,settings,1,bypass_postprocessing=bypass)
        actual[str(bypass)] = timestamps
    assert actual == {'True':[[[.01,.03]]], 'False':[[]]}
    return actual


def official_modules():
    source = ROOT/'src/nemotron'
    files = {}
    for module in (vad_utils,speaker_utils):
        relative = Path(*module.__name__.split('.')).with_suffix('.py')
        git_blob = subprocess.check_output(['git','-C',source,'rev-parse',f'{REVISION}:{relative}'],text=True).strip()
        actual = Path(module.__file__)
        assert subprocess.check_output(['git','hash-object',actual],text=True).strip() == git_blob
        files[str(relative)] = dict(git_blob=git_blob,sha256=sha(actual))
    return files


def check_run(name, proof, selection):
    folder = ROOT/'outputs'/name
    manifest = folder/'audio.jsonl'
    log = ROOT/'logs'/(name+'.log')
    assert sha(manifest)==proof['manifest_sha256'] and sha(log)==proof['log_sha256']
    bypass = logged_bypass(log.read_text())
    archive = folder/'predictions.pt.zst'
    hashes = read(folder/'predictions.pt.sha256.json')
    assert sha(archive)==hashes['compressed_sha256']
    data = subprocess.check_output(['zstd','-dc','--',archive])
    assert hashlib.sha256(data).hexdigest()==hashes['original_sha256']
    predictions = torch.load(io.BytesIO(data), map_location='cpu', weights_only=True)
    del data
    meta = predictions['metadata']
    rows = {Path(r['audio_filepath']).stem:r for r in map(json.loads,manifest.read_bytes().splitlines())}
    matrices = dict(zip(meta['recording_ids'],predictions['predictions'],strict=True))
    assert matrices.keys()==rows.keys() and Path(meta['manifest_path'])==manifest
    ids = list(matrices) if selection is None else selection
    configs = OmegaConf.structured(vad_utils.PostProcessingParams())
    ordered = {uid:rows[uid] for uid in ids}
    args = ([matrices[uid] for uid in ids],ordered,configs,meta['output_subsampling_factor'])
    previous = vad_utils.predlist_to_timestamps(*args,bypass_postprocessing=False)
    corrected = vad_utils.predlist_to_timestamps(*args,bypass_postprocessing=bypass)
    recordings = []
    for uid,old,new in zip(ids,previous,corrected,strict=True):
        hypothesis = folder/'rttm'/(uid+'.rttm')
        row = rows[uid]
        lines = speaker_utils.generate_diarization_output_lines(speaker_timestamps=new,model_spk_num=len(new))
        turns = speaker_utils.labels_to_supervisions(lines,uniq_name=uid,audio_end=row['offset']+row['duration'])
        stream = io.StringIO()
        speaker_utils.write_supervisions_to_rttm(turns,stream,recording_id=uid)
        assert stream.getvalue().encode()==hypothesis.read_bytes(), uid
        recordings.append(dict(uid=uid,turns=len(turns),speaker_tracks=len({s.speaker for s in turns}),
                               archived_rttm_sha256=sha(hypothesis),changed_streams=sum(a!=b for a,b in zip(old,new,strict=True))))
    return dict(run=name,logged_bypass=bypass,old_audit_bypass=False,raw_log_sha256=proof['log_sha256'],
                manifest_sha256=proof['manifest_sha256'],original_posterior_sha256=hashes['original_sha256'],
                recordings=recordings)


def main(pilot):
    torch.set_num_threads(1)
    control = controls()
    modules = official_modules()
    matrix = INPUTS/'nemo-count-region-matrix.json'
    runs = {name:p for condition in read(matrix)['matrix'] for name,p in condition['runs'].items()}
    assert len(runs)==48
    pilot_output = INPUTS/'nemo-timestamp-mode-pilot.json'
    if not pilot:
        previous = read(pilot_output)
        assert previous['synthetic']==control and previous['source_files']==modules
        assert all(row['changed_streams']==0 for row in previous['runs'][0]['recordings'])
    selected = ['nemo-sdm-0.32'] if pilot else sorted(runs)
    results = []
    cache = ROOT/'outputs/nemo-timestamp-bypass-regression'
    cache.mkdir(exist_ok=True)
    with (cache/'.audit.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        for name in selected:
            path = cache/(name+'.json')
            if path.is_file() and not pilot:
                result = read(path)
                folder = ROOT/'outputs'/name
                assert result['run']==name and sha(folder/'audio.jsonl')==result['manifest_sha256']==runs[name]['manifest_sha256']
                assert sha(ROOT/'logs'/(name+'.log'))==result['raw_log_sha256']==runs[name]['log_sha256']
                assert result['source_files']==modules and result['recipe_sha256']==sha(Path(__file__))
                hashes = read(folder/'predictions.pt.sha256.json')
                assert result['original_posterior_sha256']==hashes['original_sha256'] and sha(folder/'predictions.pt.zst')==hashes['compressed_sha256']
                assert all(sha(folder/'rttm'/(r['uid']+'.rttm'))==r['archived_rttm_sha256'] for r in result['recordings'])
            else:
                result = check_run(name,runs[name],['ES2004b'] if pilot else None)
                if not pilot:
                    result.update(source_files=modules,recipe_sha256=sha(Path(__file__)))
                    temporary = path.with_suffix('.pending')
                    temporary.write_text(json.dumps(result,indent=2)+'\n')
                    temporary.replace(path)
            results.append(result)
            print(name,len(result['recordings']),sum(r['changed_streams'] for r in result['recordings']),flush=True)
    all_rows = [r for result in results for r in result['recordings']]
    report = dict(upstream_revision=REVISION,source_files=modules,synthetic=control,matrix_sha256=sha(matrix),
                  total_recording_entries=len(all_rows),total_turns=sum(v['turns'] for v in all_rows),
                  changed_streams=sum(v['changed_streams'] for v in all_rows),runs=results)
    target = pilot_output if pilot else INPUTS/'nemo-timestamp-mode-full.json'
    tmp = target.with_suffix('.pending')
    tmp.write_text(json.dumps(report,indent=2)+'\n')
    tmp.replace(target)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pilot',action='store_true')
    main(parser.parse_args().pilot)
