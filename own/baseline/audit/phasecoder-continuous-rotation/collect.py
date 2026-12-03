"""Collect first and final measured results from the one-shot run without a GPU lease."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

OUT = Path(__file__).resolve().parent
os.environ.update(CUDA_VISIBLE_DEVICES='', JAX_PLATFORMS='cpu', OPENBLAS_NUM_THREADS='1')


def publish(name, content):
    p = OUT / name
    tmp = p.with_suffix('.tmp')
    tmp.write_text(content)
    tmp.replace(p)


def table(row):
    lines = ['| Held-out set | MPE | Forced hits / n | Acc@10 | MAE | All-class hits / n | Abstentions / n | Emitted MAE (n) |',
             '|---|---|---:|---:|---:|---:|---:|---:|']
    for group in ('circle','arbitrary'):
        for condition in ('correct','deranged'):
            m = row.get(group+'_'+condition)
            if m is None:
                continue
            cond = '—' if m['emitted_mae'] is None else f"{m['emitted_mae']:.2f}°"
            lines.append(f"| {group} | {condition} | {m['hits10']}/{m['n']} | {m['acc10']:.2f}% | "
                         f"{m['mae']:.2f}° | {m['full_hits10']}/{m['n']} | {m['abstained']}/{m['n']} | "
                         f"{cond} ({m['emitted']}) |")
    return '\n'.join(lines)


def collect():
    while True:
        s = json.loads((OUT/'status.json').read_text())
        out = OUT/'result.json'
        if out.exists():
            r = json.loads(out.read_text())
            if len(r['history']) > 1 and not (OUT/'FIRST_RESULTS.md').exists():
                row = r['history'][1]
                publish('FIRST_RESULTS.md', '# First trained evaluation\n\n'
                        f"Step {row['step']:,} of 48,000 on the fixed evaluation sets.\n\n{table(row)}\n")
        if s['state'] == 'stopped':
            return s.get('exit_code') or 1
        if s['state'] == 'complete':
            break
        time.sleep(15)

    subprocess.run([sys.executable,'-IB',str(OUT/'verify_endpoint.py')], check=True)
    v = json.loads((OUT/'verified.json').read_text())
    row = r['history'][-1]
    g = v['forced_acc10_gaps']
    report = f"""# Continuous rotation endpoint

The fixed 1.5M model completed 48,000 updates on 6,144,000 training examples. Both evaluation sets use the same 512 held-out utterance excerpts, source directions and ranges. Forced-direction Acc@10 was {row['circle_correct']['acc10']:.2f}% on independent rotations of the training circle and {row['arbitrary_correct']['acc10']:.2f}% on the original arbitrary arrays. Their difference was {g['circle_minus_arbitrary_pp']:+.2f} percentage points.

{table(row)}

On identical waveforms, the correct-minus-deranged coordinate difference in forced Acc@10 was {g['circle_geometry_drop_pp']:+.2f} points for the circle and {g['arbitrary_geometry_drop_pp']:+.2f} points for arbitrary arrays. The arbitrary-array distribution also changes aperture and vertical coordinates. These are single-seed, synthetic azimuth diagnostics. The earlier K4 record contains no measured endpoint on unseen rotations of its circle. [Registered design](PROTOCOL.md) · [Per-example predictions and geometry](predictions.npz)

The leased run took {s['lease_seconds']:.1f} s after {s['queue_seconds']:.1f} s of queue wait. Telemetry recorded {v['telemetry_samples']} samples with a process VRAM peak of {v['process_peak_gpu_mib']:.0f} MiB, a whole-device peak of {v['gpu_device_peak_used_mib']:.0f} MiB and a sampled worker peak RSS of {v['sampled_peak_rss_kib']/1024**2:.2f} GiB. [Resource measurements](telemetry.csv) · [Verification](verified.json)

The final named parameter tree passed reload and digest verification. Load it using the existing recipe's `R.load_trained_model(checkpoint_path)` with repeat layout. The checkpoint SHA-256 is `{v['checkpoint_sha256']}`. [Final weights](final-params.npz) · [Configuration and history](result.json)
"""
    publish('RESULTS.md',report)
    return 0


if __name__ == '__main__':
    sys.exit(collect())
