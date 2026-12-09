"""Check T2 supervision and test source-level compensation on the fixed development exchanges."""
from collections import Counter
import argparse
import json
import math
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
RESULT = HERE / 'gemma-t2-range.json'


def relative_position(scene, source):
    mics = scene['mics_rel']
    centroid = [coord + math.fsum(p[i] for p in mics) / len(mics)
                for i, coord in enumerate(scene['array_center'])]
    return tuple(pos - c for pos, c in zip(source['pos'], centroid, strict=True))


def nearest_distance_bin(meters):
    return min(range(12), key=lambda i: abs((.1 + i * 5.9 / 11) - meters))


def relative_distance_bins(scene):
    sources = [s for s in scene['sources'] if not s['dropped']]
    if len(sources) != 2:
        return 'missing_speaker'
    bins = [nearest_distance_bin(math.hypot(*relative_position(scene, s))) for s in sources]
    return 'same_bin' if bins[0] == bins[1] else 'different_bins'


def physical_t2(scene, q):
    kind, _, field, comparison = q['category'].split()
    visible = sorted((s for s in scene['sources'] if not s['dropped']), key=lambda s: s['start'])
    numbers = re.findall(r'([0-9]+(?:\.[0-9]+)?)[-\s]*(meters?|degrees?)\b', q['user'], re.I)
    threshold = None
    if q['threshold'] is not None:
        [(value, units)] = numbers
        assert units.lower().startswith('meter' if field == 'distance' else 'degree')
        threshold = float(value)
        assert threshold == q['threshold']
    else:
        assert not numbers
    positions = [relative_position(scene, s) for s in visible]
    if len(positions) != (1 if kind == 'Single' else 2):
        return 'no'
    if len(visible) == 2:
        assert visible[0]['start'] + visible[0]['n'] <= visible[1]['start']
    x, y, _ = positions[0]
    if field == 'distance':
        first = math.hypot(*positions[0])
        second = threshold if kind == 'Single' else math.hypot(*positions[1])
        assert comparison in ('closer', 'further')
        answer = first < second if comparison == 'closer' else first > second
    elif kind == 'Single':
        answer = {'left': x < 0, 'right': x > 0, 'front': y > 0, 'back': y < 0}[comparison]
    else:
        a, b = positions[1][:2]
        angle = math.degrees(math.atan2(abs(x*b-y*a), x*a+y*b))
        assert comparison in ('within', 'outside')
        answer = angle < threshold if comparison == 'within' else angle > threshold
    return 'yes' if answer else 'no'


def mode_distance(classes, first, last):
    import numpy as np
    from pllm_common import HOP, WIN
    at = np.arange(len(classes))*HOP
    selected = classes[(at >= first) & (at+WIN <= last)]
    counts = np.bincount(selected, minlength=13)
    assert len(counts) == 13 and counts.sum() == len(selected)
    emitted = counts[:12]
    winners = np.flatnonzero(emitted == emitted.max())
    value = int(winners[0]) if len(winners) == 1 and emitted.max() > 0 else None
    return dict(distance_class=value, histogram=counts.tolist())


def summarize(cases):
    def counts(mode, subset):
        pairs = 0
        valid = exact = ordered = 0
        for case in subset:
            both = []
            for name in ('original', 'exchanged'):
                rendition = case[name]
                sources = rendition[mode]
                predicted = [s['distance_class'] for s in sources]
                target = rendition['meters']
                valid += sum(i is not None for i in predicted)
                exact += sum(i == j for i, j in zip(predicted, rendition['reference_bins'], strict=True))
                hit = (None not in predicted and (predicted[0]-predicted[1])*(target[0]-target[1]) > 0)
                ordered += hit
                both.append(hit)
            pairs += all(both)
        return dict(pairs=len(subset), paired_orders=pairs, correct_orders=ordered,
                    source_slots=4*len(subset), available_bins=valid, exact_bins=exact)

    return {mode: {name: counts(mode, subset) for name, subset in
                   [('all', list(cases.values())), ('T2', [v for v in cases.values() if v['task'] == 'T2'])]}
            for mode in ('source_gain','common_gain')}


def run():
    import numpy as np
    sys.path.insert(0, str(HERE))
    from gemma_source_exchange import roster, INPUTS, FEATURES, array_digest, read, sha
    import pllm_render as render
    import pyroomacoustics as pra
    pra.constants.set('num_threads', 1)
    render.BATCH = 4
    encoder = render.Encoder()
    previous = read(INPUTS)
    assert encoder.backend == 'cpu' and encoder.digest == previous['frozen_encoder']
    cases = {}
    for sid, qi, q, renditions, refs in roster():
        modes = ('original', 'exchanged')
        assert len(refs) == 2
        if q['task'] == 'T2':
            assert refs == [physical_t2(s, q) for s in renditions]
        record = dict(task=q['task'], qa=qi)
        sounds = {}
        for name, scene in zip(modes, renditions, strict=True):
            prior = previous['cases'][sid]['renditions'][name]
            native = np.zeros((scene['n_samples'],8), np.float32)
            unit_gain = np.zeros_like(native, dtype=np.float64)
            # Independently render each unchanged RIR and dry voice. Restore the
            # unscaled image from the native source's known linear gain.
            for i, source in enumerate(scene['sources']):
                solo = dict(scene, sources=[source])
                settings, image = render.render(json.dumps(solo))
                [g] = settings['gains']
                assert math.isclose(g, prior['gains'][i], rel_tol=1e-12)
                native += image
                unit_gain += image.astype(np.float64)/g
            assert array_digest(native) == prior['wave']
            sounds[name] = native, unit_gain
        gain = math.sqrt(sum(np.vdot(n.astype(np.float64).ravel(), n.astype(np.float64).ravel()) for n,_ in sounds.values()) /
                         sum(np.vdot(u.ravel(), u.ravel()) for _,u in sounds.values()))
        record['common_gain'] = gain
        energy = Counter()
        for name, scene in zip(modes, renditions, strict=True):
            native, unity = sounds[name]
            common = (gain * unity).astype(np.float32)
            meters = [math.hypot(*relative_position(scene, src)) for src in scene['sources']]
            grid = np.linspace(.1, 6., 12)
            row = dict(meters=meters, reference_bins=[int(np.argmin(abs(grid-d))) for d in meters])
            mpe = encoder.mic_emb(scene['mics_rel'])
            for mode, wave in [('source_gain', native), ('common_gain', common)]:
                energy[mode] += float(np.sum(wave.astype(np.float64)**2))
                windows = render.windows(wave)
                chunks = [encoder.run(windows[k:k+render.BATCH], mpe)
                          for k in range(0,len(windows),render.BATCH)]
                if mode == 'source_gain':
                    with np.load(FEATURES/f'{sid}.npz', allow_pickle=False) as cached:
                        expected = cached[name][:len(windows)]
                    assert np.array_equal(np.concatenate([p[0] for p in chunks]).astype(np.float16), expected)
                classes = np.concatenate([p[1] for p in chunks])[:,1]
                row[mode] = [mode_distance(classes, src['start'], src['start']+src['n'])
                             for src in scene['sources']]
                row[mode+'_wave_sha256'] = array_digest(wave)
            record[name] = row
        assert math.isclose(energy['source_gain'], energy['common_gain'], rel_tol=1e-8)
        cases[sid] = record
    assert len(cases) == 15
    result = dict(encoder=encoder.digest, physical_inputs_sha256=sha(INPUTS), cases=cases,
                  summary=summarize(cases))
    pending = RESULT.with_suffix('.pending')
    pending.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    pending.replace(RESULT)
    print(json.dumps(result['summary']))


def verify_archives():
    """Recount the native source histograms from the two earlier 6M development archives."""
    import numpy as np
    data = HERE.parents[1]/'.artifacts/outputs/phasecoder-llm-20261202/data'
    scenes = {s['id']: s for s in map(json.loads, (data/'specs-val.jsonl').read_text().splitlines())}
    results = json.loads(RESULT.read_bytes())
    evidence = {}
    for suffix in ('val-cpu','val'):
        index = json.loads((data/f'index-{suffix}.json').read_bytes())
        archive = np.load(data/f'enc-{suffix}.npy', mmap_mode='r', allow_pickle=False)
        totals = Counter()
        for sid, case in results['cases'].items():
            entry = index[sid]
            ids = archive[entry['offset']:entry['offset']+entry['K'], 1]
            for src, current in zip(scenes[sid]['sources'], case['original']['source_gain'], strict=True):
                bins = Counter(int(value) for k, value in enumerate(ids)
                               if src['start'] <= k*2560 and k*2560+4000 <= src['start']+src['n'])
                hist = [bins[i] for i in range(13)]
                top = sorted(range(12), key=bins.__getitem__, reverse=True)
                chosen = top[0] if bins[top[0]] > bins[top[1]] else None
                totals['speakers'] += 1
                totals['windows'] += sum(hist)
                totals['identical_histograms'] += hist == current['histogram']
                totals['identical_class'] += chosen == current['distance_class']
        evidence[suffix] = dict(totals)
    assert evidence['val-cpu']['identical_histograms'] == evidence['val-cpu']['speakers'] == 30
    for case in results['cases'].values():
        for mode in ('source_gain','common_gain'):
            for variant in ('original','exchanged'):
                for src in case[variant][mode]:
                    bins = src['histogram'][:12]
                    modes = [idx for idx,key in enumerate(bins) if key == max(bins)]
                    assert src['distance_class'] == (modes[0] if len(modes) == 1 else None)
    assert results['summary'] == summarize(results['cases'])
    return evidence


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify', action='store_true')
    if parser.parse_args().verify:
        print(json.dumps(verify_archives()))
    else:
        run()
