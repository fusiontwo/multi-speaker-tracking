"""Measure a prefix-triggered channel switch with and without history for the extra channels."""
import time
from collections import defaultdict
from decimal import Decimal, ROUND_CEILING
from common.data_adapters.audio_features import Array, notsofar, load, circular, distance
from study import *

dst = out(14)
folder = dst / 'causal_channel_traces'
folder.mkdir(exist_ok=True)
members = pd.read_csv(out(1) / 'meeting_inventory.csv').set_index('meeting_id').split
inputs = pd.read_csv(ROOT / 'manifests/S/evaluation.csv')
references = pd.read_csv(ROOT / 'manifests/S/enrollment.csv')
xy = notsofar().xy
prefix_samples = 4000
rate = 16000

def measure(fn):
    walls, cpus = [], []
    for _ in range(3):
        start, cpu = time.perf_counter(), time.process_time()
        output = fn()
        walls.append(1000 * (time.perf_counter() - start))
        cpus.append(1000 * (time.process_time() - cpu))
    return output, float(np.median(walls)), float(np.median(cpus))

for mid, targets in inputs.groupby('meeting_id'):
    if members[mid] not in ('dev_set', 'eval_set'):
        continue
    path = folder / (mid + '.csv')
    if path.exists():
        continue
    masks = pd.read_csv(out(13) / 'notsofar_masks' / (mid + '.csv'))
    masks = masks[masks.strategy.eq('distributed')].drop_duplicates('k')
    channels = {r.k: [int(s) for s in r.mask.split()] for r in masks.itertuples()}
    engines = {k: Array(xy[ch]) for k,ch in channels.items()}
    centers = {}
    for k in (4, 6, 7):
        angles = defaultdict(list)
        for r in references[references.meeting_id.eq(mid)].itertuples():
            pp = json.loads(r.channels)
            wave = load([ROOT/'data'/pp[j] for j in channels[k]], r.start_time, r.end_time)
            angles[r.speaker].append(engines[k](wave))
        centers[k] = {s: circular(values) for s,values in angles.items()}
    rows = []
    for r in targets.itertuples():
        pp = [ROOT/'data'/p for p in json.loads(r.channels)]
        start = (Decimal(str(r.start_time)) * rate).to_integral_value(rounding=ROUND_CEILING) / rate
        end = Decimal(str(r.end_time))
        def process(k, a, b):
            wave = load([pp[j] for j in channels[k]], a, b)
            angle = engines[k](wave)
            scores = {s: distance(angle, theta) for s, theta in centers[k].items()}
            ordered = sorted(scores.values())
            return min(scores, key=scores.get), ordered[1]-ordered[0]
        t = dict(meeting_id=mid, utterance_id=r.utterance_id)
        pilot_end = min(end, start + Decimal(prefix_samples)/rate)
        (pilot, margin), wall, cpu = measure(lambda: process(4, start, pilot_end))
        t.update(pilot=pilot, prefix_margin=margin, pilot_wall_ms=wall, pilot_cpu_ms=cpu,
                 observed_prefix_s=float(pilot_end-start))
        # Keep the original four channels live; the extra three first become available on
        # a 20 ms scheduling tick after classification of the initial quarter-second.
        wait_ticks = max(1, int(np.ceil(wall / 20)))
        switch = pilot_end + Decimal(wait_ticks) / 50
        t.update(switch_offset_s=float(switch-start), suffix_s=max(0., float(end-switch)),
                 can_switch=end-switch >= Decimal(512)/rate)
        for k in (4,6,7):
            (pred, _), w, c = measure(lambda: process(k,start,end))
            t.update({f'fixed{k}':pred, f'wall{k}_ms':w, f'cpu{k}_ms':c})
        if t['can_switch']:
            (pred, _), w, c = measure(lambda: process(7,switch,end))
            t.update(suffix7=pred, suffix7_wall_ms=w, suffix7_cpu_ms=c)
        else:
            t.update(suffix7='', suffix7_wall_ms=0., suffix7_cpu_ms=0.)
        rows.append(t)
    csv(pd.DataFrame(rows), path)
    print(mid, len(rows), flush=True)
dump(dict(meetings=len(list(folder.glob('*.csv'))), prefix_samples=prefix_samples, sample_rate=rate,
          scheduling_tick_ms=20, min_new_window_samples=512, warmup='geometry-specific enrollment before trials; median of 3 per-window CPU and wall measurements includes WAV read, SRP, label selection',
          scope='known onset, recorded seven-channel streams; read first 0.25 s on four, then start additional channels on next 20 ms tick. No access to pre-switch samples on extra channels in the unbuffered condition. No hardware switching or power inference.'),
     dst/'causal_acquisition.json')
