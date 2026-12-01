"""Re-audit: A vs B official decodes per condition: run windows, per-session hypothesis files byte-identical or not. Read-only."""
import json, time
from pathlib import Path
base = Path('/home/yereum/proj/multi-speaker/own/baseline')
RUNS = ['dicow-lsmix-1-oracle-ctc-native', 'dicow-lsmix-1-diar-direct-ctc-native', 'dicow-lsmix-2-oracle-ctc-native',
        'dicow-lsmix-2-diar-direct-ctc-native', 'dicow-ami-sdm-oracle-ctc-native']
out = {}
for run in RUNS:
    r = {i: json.loads((base/'evidence/inputs'/f'dicow-official-tree-condition-{i}-{run}.json').read_bytes()) for i in 'ab'}
    w = {i: Path(r[i]['official_all_session_wer']).parent/'wer' for i in 'ab'}
    same = diff = 0
    for s in sorted(p.name for p in w['a'].iterdir()):
        for f in ('tcp_wer_hyp.json', 'ref.json', 'tc_orc_wer_hyp.json'):
            if (w['a']/s/f).read_bytes() == (w['b']/s/f).read_bytes():
                same += 1
            else:
                diff += 1
    fmt = lambda t: time.strftime('%m-%d %H:%M:%S', time.localtime(t))
    out[run] = dict(window_a=[fmt(r['a']['started_unix']), fmt(r['a']['finished_unix'])], window_b=[fmt(r['b']['started_unix']), fmt(r['b']['finished_unix'])],
                    overlap=not (r['a']['finished_unix'] < r['b']['started_unix'] or r['b']['finished_unix'] < r['a']['started_unix']),
                    files_identical=same, files_differing=diff)
(base/'audit/reaudit-dicow/out/q1_a_vs_b.json').write_text(json.dumps(out, indent=1)+'\n')
print(json.dumps(out, indent=1))
