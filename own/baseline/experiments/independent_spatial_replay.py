"""Replay only the frozen 10k test branch from PCM, including the original Kaldi ASR."""
import argparse
import fcntl
from hashlib import sha256
from pathlib import Path
from experiments.independent_paths import AUDIT
import json
import tempfile
import numpy as np
import torch
from evaluation.io import read_jsonl, digest
from experiments.spatialnet_paper_streams import OUT, STAGE, WEIGHTS, run_group, separate_rows, decode_streams
from baselines.spatialnet.system import load_trained
from baselines.spatialnet.infer_milestone import load


def staged_group(stage, rows, model, directory, out, key):
    expected_ids = [r["utterance_id"] for r in rows]
    if out.exists():
        previous = json.loads(out.read_text())
        if previous["key"] != key or [r["uid"] for r in previous["rows"]] != expected_ids:
            raise ValueError(f"Unexpected completed SpatialNet batch: {out}")
        return
    if stage == "separate" and not directory.exists():
        waves, decisions, seconds = separate_rows(rows, model)
        with tempfile.TemporaryDirectory(dir=directory.parent) as scratch:
            work = Path(scratch) / "separated"
            work.mkdir()
            bundle = work / "streams.npz"
            np.savez(bundle, **waves)
            manifest = dict(key=key, rows=decisions, separation_seconds=seconds, archive_sha256=digest(bundle))
            (work / "manifest.json").write_text(json.dumps(manifest))
            work.rename(directory)
    manifest = json.loads((directory / "manifest.json").read_text())
    if manifest["key"] != key or [r["uid"] for r in manifest["rows"]] != expected_ids:
        raise ValueError(f"Unexpected spatial separation: {directory}")
    if stage == "decode":
        bundle = directory / "streams.npz"
        if digest(bundle) != manifest["archive_sha256"]:
            raise ValueError(f"Changed spatial stream archive: {bundle}")
        with np.load(bundle, allow_pickle=False) as data:
            waves = {}
            for row, original in zip(manifest["rows"], rows):
                if row["source_sha256"] != original["audio_sha256"]:
                    raise ValueError(f"Changed input identity: {row['uid']}")
                for i, expected in enumerate(row["stream_sha256"]):
                    name = f"{row['uid']}_{i}"
                    wave = data[name]
                    if sha256(wave.astype("<f4", copy=False).tobytes()).hexdigest() != expected:
                        raise ValueError(f"Changed separator output: {name}")
                    waves[name] = wave
        decode_streams(waves, manifest["rows"], manifest["separation_seconds"], out, key)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--first-batch', type=int, default=0)
    parser.add_argument('--stop-batch', type=int, default=40)
    parser.add_argument('--milestone', type=Path, help='Evaluate another frozen training checkpoint')
    parser.add_argument('--output', type=Path, help='Separate batch output for a new checkpoint')
    parser.add_argument('--stage', choices=['combined', 'separate', 'decode'], default='combined')
    parser.add_argument('--staging', type=Path)
    args=parser.parse_args()
    if bool(args.milestone) != bool(args.output):
        parser.error('Supply both --milestone and --output')
    if args.stage != 'combined' and (not args.milestone or not args.staging):
        parser.error('Separate stages require a milestone and a waveform staging directory')
    if args.staging:
        args.staging.mkdir(parents=True, exist_ok=True)
    if not 0 <= args.first_batch < args.stop_batch <= 40: raise ValueError('Invalid test batch range')
    target = args.output or AUDIT/'spatialnet'
    target.mkdir(parents=True, exist_ok=True)
    locks = target / '.locks'
    locks.mkdir(exist_ok=True)
    rows = read_jsonl('results/metrics/libricss_original_asr_test/inputs.jsonl')
    inputs = [{k:r[k] for k in ('utterance_id','path','frames','audio_sha256')} for r in rows]
    key = dict(plan=digest(OUT/'plan.json'), split='test', weight=digest(WEIGHTS[10000]))
    torch.manual_seed(2026)
    torch.set_num_threads(2)
    if args.milestone:
        if args.stage == 'decode':
            proof = json.loads(args.milestone.read_text())
            if digest(proof['checkpoint']) != proof['checkpoint_sha256']:
                raise ValueError('Changed checkpoint')
            model = None
        else:
            model, proof = load(args.milestone, 'cuda')
        key.update(weight=proof['checkpoint_sha256'], milestone=digest(args.milestone))
    else:
        model = load_trained(WEIGHTS[10000], 'cuda')[0].eval()
    for start in range(args.first_batch*STAGE, min(len(inputs),args.stop_batch*STAGE), STAGE):
        out = target/f'{start:04}.json'
        with (locks/f'{start:04}').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            rows = inputs[start:start+STAGE]
            if args.stage == 'combined':
                run_group(rows, model, out, key)
            else:
                staged_group(args.stage, rows, model, args.staging/f'{start:04}', out, key)
        if args.stage == 'separate':
            print('separated batch', start, len(rows), flush=True)
            continue
        current = json.loads(out.read_text())
        if not args.milestone:
            previous = json.loads((OUT/'test/10000'/out.name).read_text())
            if current['rows'] != previous['rows']:
                raise ValueError(f'Independent predictions differ in {out}')
        print('verified batch', start, len(current['rows']), flush=True)
    batches = sorted(target.glob('[0-9][0-9][0-9][0-9].json'))
    if args.milestone and len(batches) == 40:
        if any(json.loads(path.read_text())['key'] != key for path in batches):
            raise ValueError('Found results from a different training checkpoint')
        index = dict(milestone=str(args.milestone), milestone_sha256=digest(args.milestone),
                     weight=key['weight'], batch_files={p.name:digest(p) for p in batches})
        (target/'manifest.json').write_text(json.dumps(index, indent=2)+'\n')
if __name__ == '__main__':
    main()
