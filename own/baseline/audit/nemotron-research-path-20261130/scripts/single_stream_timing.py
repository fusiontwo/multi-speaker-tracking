"""Single-stream compute timing of the official Nemotron streaming inference (diagnostic only; nothing is scored).

Runs the unmodified official e2e_diarize_speech.py (NeMo 9b3fd80, env nemotron-official-cu13) in this process via runpy, on ONE
AMI SDM meeting, with the arguments recipes/nemotron.py builds for the latency, except no_der=true (no scoring) and outputs in
the audit folder. Instrumentation (runtime only, no file of the official tree is changed):
  * SortformerEncLabelModel.forward_streaming_step is wrapped at class level with torch.cuda.synchronize() before and after,
    giving the synchronized wall time of every streaming step (the official InferenceProfiler then wraps the instance method
    as usual and still reports its own CUDA-event totals in the log);
  * SortformerEncLabelModel.test_batch is wrapped to record its wall time and CUDA memory before/after;
  * a thread samples nvidia-smi every 0.2 s for this process's total GPU memory (includes the CUDA context).
Usage: python timing.py OUT_DIR LATENCY MEETING
"""
import json
import os
import runpy
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

T_START = time.perf_counter()
R = Path('/home/yereum/speech-official-XyMSS1')
out, latency, meeting = Path(sys.argv[1]).resolve(), sys.argv[2], sys.argv[3]
out.mkdir(parents=True, exist_ok=False)
TABLE = {'30.4': (40, 340, 40, 300), '1.04': (264, 9, 4, 222), '0.64': (264, 6, 2, 222), '0.32': (264, 3, 1, 222)}  # recipes/nemotron.py:57
fifo, chunk, right, update = TABLE[latency]
row = next(json.loads(l) for l in (R / 'outputs/nemo-official-cu13-sdm-30.4/audio.jsonl').read_text().splitlines()
           if Path(json.loads(l)['audio_filepath']).stem == meeting)
wav = out / (meeting + '.wav')
wav.symlink_to(Path(row['audio_filepath']).resolve())
manifest = out / 'audio.jsonl'
manifest.write_text(json.dumps(dict(row, audio_filepath=str(wav))) + '\n')
script = R / 'src/nemotron/examples/speaker_tasks/diarization/neural_diarizer/e2e_diarize_speech.py'
args = ['model_path=' + str(R / 'models/nemotron/Nemotron-3-Diarization.nemo'), 'dataset_manifest=' + str(manifest),
        'batch_size=32', 'collar=0', 'ignore_overlap=false', 'precision=bf16', 'compile_encoder=false', 'max_batch_dur=3000.0',
        'chunk_left_context=0', 'spkcache_len=264', f'chunk_len={chunk}', f'chunk_right_context={right}', f'fifo_len={fifo}',
        f'spkcache_update_period={update}', 'no_der=true', 'out_preds_tensors=' + str(out / 'predictions.pt')]
(out / 'command.json').write_text(json.dumps([sys.executable, str(script), *args], indent=2) + '\n')

import torch  # noqa: E402
from nemo.collections.asr.models import SortformerEncLabelModel  # noqa: E402

steps, info = [], {}
orig_step = SortformerEncLabelModel.forward_streaming_step
orig_test = SortformerEncLabelModel.test_batch


def timed_step(self, *a, **k):
    torch.cuda.synchronize()
    s = time.perf_counter()
    r = orig_step(self, *a, **k)
    torch.cuda.synchronize()
    steps.append(time.perf_counter() - s)
    return r


def timed_test(self, *a, **k):
    torch.cuda.synchronize()
    info['allocated_before_inference_bytes'] = torch.cuda.memory_allocated()
    info['peak_allocated_before_inference_bytes'] = torch.cuda.max_memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    s = time.perf_counter()
    try:
        return orig_test(self, *a, **k)
    finally:
        torch.cuda.synchronize()
        info['test_batch_wall_s'] = time.perf_counter() - s
        info['peak_allocated_inference_bytes'] = torch.cuda.max_memory_allocated()
        info['peak_reserved_inference_bytes'] = torch.cuda.max_memory_reserved()


SortformerEncLabelModel.forward_streaming_step = timed_step
SortformerEncLabelModel.test_batch = timed_test

smi_peak = {'mib': 0, 'samples': 0}
stop = threading.Event()


def sampler():
    pid = str(os.getpid())
    while not stop.is_set():
        try:
            q = subprocess.run(['nvidia-smi', '--query-compute-apps=pid,used_memory', '--format=csv,noheader,nounits'],
                               capture_output=True, text=True, timeout=5).stdout
            for line in q.splitlines():
                p, m = [x.strip() for x in line.split(',')[:2]]
                if p == pid:
                    smi_peak['mib'] = max(smi_peak['mib'], int(m))
            smi_peak['samples'] += 1
        except Exception:
            pass
        stop.wait(0.2)


th = threading.Thread(target=sampler, daemon=True)
th.start()
os.chdir(out)
sys.path.insert(0, str(script.parent))
sys.argv = [str(script), *args]
t_run = time.perf_counter()
try:
    runpy.run_path(str(script), run_name='__main__')
finally:
    stop.set()
    th.join(timeout=10)
    t_end = time.perf_counter()
    duration = row['duration']
    WARM = 5
    steady = steps[WARM:]
    chunk_s = chunk * 0.08
    def q(v, p):
        v = sorted(v)
        return v[min(len(v) - 1, int(round(p * (len(v) - 1))))] if v else None
    half = steps[len(steps) // 2:]
    res = dict(
        meeting=meeting, audio_duration_s=duration, latency=latency,
        settings=dict(spkcache_len=264, fifo_len=fifo, chunk_len=chunk, chunk_right_context=right, chunk_left_context=0,
                      spkcache_update_period=update, batch=1, precision='bf16', max_batch_dur='3000.0 (inactive: one recording)'),
        torch=torch.__version__, cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(0),
        wall_total_s=t_end - T_START, wall_script_s=t_end - t_run, test_batch_wall_s=info.get('test_batch_wall_s'),
        steps=len(steps), warmup_steps_excluded=WARM,
        step_ms=dict(first=[1000 * x for x in steps[:WARM]],
                     mean=1000 * statistics.mean(steady) if steady else None,
                     median=1000 * statistics.median(steady) if steady else None,
                     p90=1000 * q(steady, 0.9), p99=1000 * q(steady, 0.99), max=1000 * max(steady) if steady else None,
                     second_half_median=1000 * statistics.median(half) if half else None),
        step_sum_s=sum(steps), step_sum_after_warmup_s=sum(steady),
        chunk_duration_s=chunk_s,
        step_rtf_median=(statistics.median(steady) / chunk_s) if steady else None,
        step_rtf_p99=(q(steady, 0.99) / chunk_s) if steady else None,
        rtf_steps=sum(steps) / duration, rtf_test_batch=(info.get('test_batch_wall_s') or 0) / duration,
        memory=dict(allocated_before_inference_mib=info.get('allocated_before_inference_bytes', 0) / 2**20,
                    peak_allocated_before_inference_mib=info.get('peak_allocated_before_inference_bytes', 0) / 2**20,
                    peak_allocated_inference_mib=info.get('peak_allocated_inference_bytes', 0) / 2**20,
                    peak_reserved_inference_mib=info.get('peak_reserved_inference_bytes', 0) / 2**20,
                    nvidia_smi_process_peak_mib=smi_peak['mib'], nvidia_smi_samples=smi_peak['samples']),
        step_times_ms=[round(1000 * x, 4) for x in steps])
    (out / 'timing.json').write_text(json.dumps(res, indent=1) + '\n')
    print('TIMING', json.dumps({k: v for k, v in res.items() if k not in ('step_times_ms',)}), flush=True)
