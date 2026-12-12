"""Render the validated full-duration results from the independent comparator."""
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
folder = Path(sys.argv[1]).resolve()
assert folder.parent == HERE
summary = json.loads((folder/'summary.json').read_bytes())
resources = json.loads((folder/'resources.json').read_bytes())
assert summary['verified'] and summary['forwards']==256
names = {'disjoint12':'12 disjoint', 'all16':'All 16', 'overlap4':'4 prior crop IDs'}
lines = [
    '# Fixed-4 SPATEX whole-waveform level intervention', '',
    'Each of 16 held-out scenes spans 2 seconds at 8 kHz. A single gain on all four channels placed source 1 at −9 or +9 dB relative to source 0 on mic 0. Both frozen checkpoints received the two native direction cues on each identical mixture. The primary cohort comprises the 12 scenes outside the earlier crop intervention. The four overlapping IDs are 0, 5, 10 and 15. [Preregistration](PREREG.md)', '',
    '## Cue-switch margin', '',
    'Values are mean dB. For each waveform, the margin is SI-SNR to source 1 minus SI-SNR to source 0. Switching from cue 0 to cue 1 yields the change in that margin. Positive values favor the newly requested source.', '',
    '| Cohort | Checkpoint | Original | Unity sham | −9 dB | +9 dB |',
    '|---|---|---:|---:|---:|---:|',
]
for group,label in names.items():
    for m in ('hold3','85.pt'):
        d=summary['groups'][group]['models'][m]['arms']
        lines.append('| '+' | '.join([label,m,*[f"{d[arm]['mean_cue_switch_margin_db']:+.2f}" for arm in ('original','sham','low','high')]])+' |')
lines.extend(['','## Requested source versus louder source','','A conflict is cue 1 at −9 dB or cue 0 at +9 dB. Each scene contributes two conflict trials. The first two counts rank the manipulated pair by SI-SNR. The remaining counts rank all three source images.', '',
              '| Cohort | Checkpoint | Conflict trials | Requested wins pair | Louder wins pair | Pair ties | Requested first of 3 | Louder pair member first of 3 | Source 2 first |',
              '|---|---|---:|---:|---:|---:|---:|---:|---:|'])
for group,label in names.items():
    for m in ('hold3','85.pt'):
        d=summary['groups'][group]['models'][m]['trials']['conflict']
        lines.append('| '+' | '.join(map(str,[label,m,*[d[k] for k in ('n','requested','louder','pair_tie','requested_top3','louder_member_top3','third_top3')]]))+' |')
lines.extend(['','## Verification','',
    f"All 16 original mixture and target-image hashes matched the prior roster. The 64 original/sham pairs produced identical output bytes. Independent NumPy scoring of all 256 forwards differed from the native SI-SNR by at most {summary['numpy_max_abs_score_delta_db']:.3g} dB. The release original scores for both cues on all 16 scenes agreed with the archived six-thread direction comparator to {summary['archived_release_max_abs_score_delta_db']:.3g} dB, with the same pair winners.",
    '', f"The worker ran on CPUs 8–9 for {resources['elapsed_seconds']/60:.2f} min, with a peak RSS of {resources['peak_rss_kib']/1024:.1f} MiB. CUDA initialization was {str(resources['cuda_initialized']).lower()}.",
    '', 'The cohort summaries also include concordant trials, true global loudness, joint handoffs, requested-source SI-SNR improvement and high-minus-low changes at fixed cue. Each per-scene entry carries its crop-overlap marker. [Verified cohort results]('+folder.name+'/summary.json) · [Scene table]('+folder.name+'/scene-table.csv) · [Raw per-forward scores]('+folder.name+'/scores.jsonl) · [Checkpoint and resource manifest]('+folder.name+'/run.json)'])
(HERE/'README.md').write_text('\n'.join(lines)+'\n')
paths=[HERE/n for n in ('PREREG.md','frozen.sha256','README.md','publish.py','preflight.json','disk.json')]
paths += [folder/n for n in ('run.json','summary.json','roster.json','scores.jsonl','resources.json','scene-table.csv')]
(HERE/'evidence.sha256').write_text(''.join(f'{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(HERE)}\n' for p in paths))
