"""Nemotron AMI SDM 0.32 s: input-perturbation (floating-point sensitivity) control, ONE factor changed. PROTOCOL.md
"Registered 2026-12-02 ...: Nemotron AMI SDM 0.32 s one-LSB dither control (NEM 9.2)".

    <cu13 python> tools/nemotron_lowlat_dither_20261202.py SEED [SEED ...]    # caller holds the EXCLUSIVE GPU lease

The stored stack-A command of .artifacts/outputs/nemo-official-cu13-sdm-0.32 (official e2e_diarize_speech.py, NeMo 9b3fd80,
torch 2.12.0+cu132, max_batch_dur=3000 = shown bitwise equal to the card batch composition, bf16, batch 32, 0.32 s settings) on the
same 16 Array1-01 recordings with ONE change: each PCM16 sample gets seeded TPDF dither in {-1, 0, +1} LSB (the definition of
tools/nemo_dither_sensitivity.py, 2026-11-28, numpy default_rng(SEED)). Dithered WAVs live in /dev/shm and are removed after the run;
the prediction-tensor export is not requested (output option only; RTTMs are written by the script as before). Scored with
recipes/nemo_score.py (NeMo scorer, collar 0, overlap included). Outputs .artifacts/outputs/nemotron-lowlat-dither-20261202/seed-<N>/.
"""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import soundfile as sf

base = Path(__file__).resolve().parents[1]
root = (base/'.artifacts').resolve()
sys.path.insert(0, str(base/'tools'))
import nemo_managed  # noqa: E402

SOURCE = root/'outputs/nemo-official-cu13-sdm-0.32'
OUT = root/'outputs/nemotron-lowlat-dither-20261202'
SHM = Path('/dev/shm/nemotron-lowlat-dither-20261202')
PY = root/'env/nemotron-official-cu13/bin/python'
ENV = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', HF_HUB_OFFLINE='1')
for key in ('PYTHONPATH', 'NEMO_MANAGED_ALLOC', 'NEMO_HOOK_MAIN', 'NEMOTRON_LEAN', 'NEMOTRON_LEAN_SPY', 'NEMO_MEMORY_STATS', 'PYTORCH_CUDA_ALLOC_CONF'):
    ENV.pop(key, None)  # the stored A run's environment (no allocator setting, no hook)


def run(seed):
    out = OUT/f'seed-{seed}'
    assert not out.exists(), f'{out} exists (one attempt per seed)'
    out.mkdir(parents=True)
    scratch = SHM/f'seed-{seed}'
    scratch.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(int(seed))
    rows = [json.loads(line) for line in (SOURCE/'audio.jsonl').read_text().splitlines()]
    assert len(rows) == 16
    inputs = {}
    with (out/'audio.jsonl').open('w') as manifest:
        for row in rows:
            uid = Path(row['audio_filepath']).stem
            pcm, rate = sf.read(os.path.realpath(row['audio_filepath']), dtype='int16')
            assert pcm.ndim == 1 and rate == 16000 and abs(len(pcm) / rate - row['duration']) < 1e-6
            dither = rng.integers(0, 2, pcm.shape, dtype=np.int32) + rng.integers(0, 2, pcm.shape, dtype=np.int32) - 1
            audio = np.clip(pcm.astype(np.int32) + dither, -32768, 32767).astype(np.int16)
            wav = scratch/f'{uid}.wav'
            sf.write(wav, audio, rate, subtype='PCM_16')
            inputs[uid] = dict(source=os.path.realpath(row['audio_filepath']), changed_samples=int(np.count_nonzero(audio != pcm)),
                               samples=int(len(pcm)), dithered_pcm_sha256=hashlib.sha256(audio.tobytes()).hexdigest())
            manifest.write(json.dumps(dict(row, audio_filepath=str(wav))) + '\n')
    stored = json.loads((SOURCE/'command.json').read_bytes())
    argv = [str(PY), stored[1]]
    for arg in stored[2:]:
        key = arg.split('=', 1)[0]
        if key == 'out_preds_tensors':
            continue
        argv.append({'dataset_manifest': f'dataset_manifest={out/"audio.jsonl"}', 'out_rttm_dir': f'out_rttm_dir={out/"rttm"}'}.get(key, arg))
    (out/'command.json').write_text(json.dumps(argv, indent=2) + '\n')
    monitor = nemo_managed.run_monitored(argv, out, ENV, out/'inference.log', time_limit_s=1200, min_available_gib=12.0, max_swap_growth_gib=1.0)
    shutil.rmtree(scratch)  # temporary dithered inputs in RAM (hashes kept in record.json)
    record = dict(seed=int(seed), source_run=SOURCE.name, factor='TPDF dither {-1,0,+1} LSB, numpy default_rng(seed)', inputs=inputs,
                  command=argv[2:], monitor=monitor, tool_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    if monitor['exit_code'] == 0 and not monitor['stopped_by_guard']:
        done = subprocess.run([str(PY), str(base/'recipes/nemo_score.py'), str(out)], cwd=base, env=dict(ENV, CUDA_VISIBLE_DEVICES=''),
                              capture_output=True, text=True)
        (out/'score.log').write_text(done.stdout + done.stderr)
        record['score'] = json.loads((out/'score.json').read_bytes()) if (out/'score.json').is_file() else None
        record['rttm_sha256'] = {p.stem: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((out/'rttm').glob('*.rttm'))}
    (out/'record.json').write_text(json.dumps(record, indent=1) + '\n')
    print('seed', seed, json.dumps({k: monitor.get(k) for k in ('exit_code', 'wall_s', 'stopped_by_guard', 'gpu_used_max_mib')}),
          json.dumps({k: (record.get('score') or {}).get(k) for k in ('DER_percent', 'SCA_percent', 'speaker_count_MAE')}), flush=True)
    return monitor['exit_code']


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    sys.exit(max(run(s) for s in sys.argv[1:]))
