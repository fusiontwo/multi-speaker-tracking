"""Re-audit: every speaker item of each condition (oracle: reference speakers per cut; DiariZen: the driver cut set's
speakers per cut) appears in the official hypothesis of its session, and no foreign speaker or session appears. Read-only."""
import gzip, json
from pathlib import Path
base = Path('/home/yereum/proj/multi-speaker/own/baseline')
load = lambda p: [json.loads(l) for l in gzip.open(p, 'rt')]
uid = lambda c: c['id'] if c['type'] == 'MixedCut' else c['recording']['id']
sups = lambda c: c.get('supervisions', []) if c['type'] != 'MixedCut' else [s for t in c['tracks'] for s in t['cut'].get('supervisions', [])]
import sys
RUNS = sys.argv[1:]
out = {}
for run in RUNS:
    for inst in 'ab':
        rp = base/'evidence/inputs'/f'dicow-official-tree-condition-{inst}-{run}.json'
        if not rp.is_file():
            out[f'{run}:{inst}'] = dict(note='no record yet'); print(run, inst, 'no record yet'); continue
        rec = json.loads(rp.read_bytes())
        cuts = load(rec['diarization_manifest'] or rec['manifest'])
        ref_ids = [uid(c) for c in load(rec['manifest'])]
        w = Path(rec['official_all_session_wer']).parent/'wer'
        missing, foreign, items, wrong_session = [], [], 0, 0
        for c, sid_ref in zip(cuts, ref_ids):
            spk = {s['speaker'] for s in sups(c)}
            items += len(spk)
            hyp = json.loads((w/sid_ref/'tcp_wer_hyp.json').read_bytes())
            hs = {h['speaker'] for h in hyp}
            wrong_session += sum(h['session_id'] != sid_ref for h in hyp)
            missing += [(sid_ref, s) for s in spk - hs]
            foreign += [(sid_ref, s) for s in hs - spk]
        out[f'{run}:{inst}'] = dict(items=items, speakers_without_hypothesis_words=len(missing), examples_missing=missing[:5],
                                    foreign_speakers=len(foreign), examples_foreign=foreign[:5], segments_with_wrong_session=wrong_session)
        print(run, inst, out[f'{run}:{inst}'])
(base/'audit/reaudit-dicow/out/phase2b2/p2b2_items.json').write_text(json.dumps(out, indent=1)+'\n')
