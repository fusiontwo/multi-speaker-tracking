"""Re-audit final: the DiCoW fresh-sample regression (PROTOCOL.md 00:47 criteria) re-checked from its files (read-only):
mini cut lists = the condition manifest's first 16 cuts (oracle), the same cuts with installation a's driver cut set (DiariZen
segments, an even item count), the first 4 cuts (driver); every fresh ref.json / tcp_wer_hyp.json / tc_orc_wer_hyp.json byte-identical
to installation a's whole-condition decode, every fresh RTTM byte-identical to driver a's. Writes out/final/fresh_sample_dicow.json."""
import gzip, json
from pathlib import Path
base = Path('/home/yereum/proj/multi-speaker/own/baseline')
root = Path('/home/yereum/speech-official-XyMSS1')
F = root/'outputs/fresh-sample-20261130-0912'
load = lambda p: [json.loads(l) for l in gzip.open(p, 'rt')]
run = 'dicow-lsmix-2-oracle-ctc-native'; drun = 'dicow-lsmix-2-diar-direct-ctc-native'
manifest = load(root/'data/manifests/librispeechmix/librispeechmix_cutset_test-clean-2mix.jsonl.gz')
drv = json.loads((base/'evidence/inputs'/f'dicow-official-diarizen-driver-{drun}.json').read_bytes())
dcuts = load(drv['diar_manifest'])
res = {}
def compare(fresh_dir, stored_rec):
    stored = Path(json.loads((base/'evidence/inputs'/stored_rec).read_bytes())['official_all_session_wer']).parent/'wer'
    fresh_wer, = [p for p in (fresh_dir/'decode').rglob('wer') if p.is_dir()]
    same = diff = 0; bad = []
    for s in sorted(p.name for p in fresh_wer.iterdir()):
        for f in ('ref.json', 'tcp_wer_hyp.json', 'tc_orc_wer_hyp.json'):
            if (fresh_wer/s/f).read_bytes() == (stored/s/f).read_bytes(): same += 1
            else: diff += 1; bad.append(f'{s}/{f}')
    return dict(sessions=len(list(fresh_wer.iterdir())), identical=same, differing=diff, examples=bad[:3])
m = load(F/'dicow-oracle/mini.jsonl.gz')
res['oracle'] = dict(mini_is_first_16=m == manifest[:16], **compare(F/'dicow-oracle', f'dicow-official-tree-condition-a-{run}.json'))
m = load(F/'dicow-diarizen-segments/mini.jsonl.gz'); md = load(F/'dicow-diarizen-segments/mini-diar.jsonl.gz')
items = sum(len({s['speaker'] for t in c['tracks'] for s in t['cut'].get('supervisions', [])}) if c['type'] == 'MixedCut' else len({s['speaker'] for s in c.get('supervisions', [])}) for c in md)
res['diarizen_segments'] = dict(cuts=len(m), mini_is_manifest_prefix=m == manifest[:len(m)], mini_diar_is_driver_prefix=md == dcuts[:len(md)], items=items, even=items % 2 == 0,
                                **compare(F/'dicow-diarizen-segments', f'dicow-official-tree-condition-a-{drun}.json'))
m = load(F/'dicow-segment-driver/mini.jsonl.gz')
same = sum((F/'dicow-segment-driver/rttm'/p.name).read_bytes() == p.read_bytes() for p in (Path(drv['attempt'])/'rttm').iterdir() if (F/'dicow-segment-driver/rttm'/p.name).is_file())
res['segment_driver'] = dict(mini_is_first_4=m == manifest[:4], fresh_rttm=len(list((F/'dicow-segment-driver/rttm').glob('*.rttm'))), identical_to_driver_a=same,
                             failed_lines=(F/'dicow-segment-driver/driver.log').read_text(errors='replace').count('Failed to process cut'))
(base/'audit/reaudit-dicow/out/final/fresh_sample_dicow.json').write_text(json.dumps(res, indent=1) + '\n')
print(json.dumps(res, indent=1))
