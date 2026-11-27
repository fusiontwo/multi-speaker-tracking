"""Locate unmatched NeMo tracks in the original AMI word/sound annotations and DiariZen outputs."""
from collections import Counter, defaultdict
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET
from zipfile import ZipFile

from dicow_runs import aligned_path, base, cuts, root


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def seconds(value):
    return Decimal(str(value))


def rttm(path):
    rows = []
    for line in path.read_text().splitlines():
        fields = line.split()
        if fields and fields[0] == 'SPEAKER':
            start = seconds(fields[3])
            rows.append((start, start + seconds(fields[4]), fields[7]))
    return rows


def intersect(streams):
    """Integrate union time, including coincident/overlapping intervals without double counting."""
    events = defaultdict(Counter)
    for tag, spans in streams.items():
        for left, right in spans:
            if right > left:
                events[left][tag] += 1
                events[right][tag] -= 1
    times = sorted(events)
    active = Counter()
    bins = Counter()
    for left, right in zip(times, times[1:]):
        active.update(events[left])
        if active['track'] > 0:
            tags = tuple(sorted(k for k in active if k != 'track' and active[k] > 0))
            bins[tags] += right - left
    categories = {k: sum((v for tags,v in bins.items() if k in tags), Decimal(0)) for k in streams if k != 'track'}
    silence = {k: sum((v for tags, v in bins.items() if 'forced' not in tags and ('word' in tags, 'vocal' in tags) == flags), Decimal(0))
               for k, flags in [('manual_word_only', (True,False)), ('manual_vocal_only', (False,True)),
                                ('both_manual', (True,True)), ('neither_manual', (False,False))]}
    return dict(total_s=float(sum(bins.values())), intersection_s={k:float(v) for k,v in sorted(categories.items())},
                during_forced_reference_silence_s={k:float(v) for k,v in silence.items()})


def control():
    spans = dict(track=[(0, 5)], forced=[(2, 3)], word=[(0, 2), (1, 3)], vocal=[(1, 4),(4, 5)],
                 other=[(5, 6)])
    measured = intersect(spans)
    assert measured['intersection_s'] == dict(forced=1, other=0, vocal=4, word=3)
    assert measured['during_forced_reference_silence_s'] == dict(manual_word_only=1,manual_vocal_only=2,both_manual=1,neither_manual=0)
    return measured


def main():
    inputs = base / 'evidence/inputs'
    lock = read(base / 'locks/ami-annotations.json')
    archive = root / 'docs/ami-anno.zip'
    assert sha(archive) == lock['sha256']
    prior = read(inputs/'nemo-ami-extra-track-attribution.json')
    mask_path = aligned_path('ami-sdm')
    masks = {c['recording']['id'][4:]: c for c in cuts(mask_path)}
    conditioning = read(inputs/'dicow-ami-sdm-conditioning-full.json')
    assert sha(mask_path) == conditioning['cutset_sha256'][1]
    measurements = {}
    cached_events = {}
    with ZipFile(archive) as annotations:
        for condition in prior['measured']:
            if condition['channel'] != 'sdm':
                continue
            primary, repeat = [root/'outputs'/name for name in condition['runs']]
            manifest = {Path(r['audio_filepath']).stem:r for r in map(json.loads,(primary/'audio.jsonl').read_bytes().splitlines())}
            records = {}
            for item in condition['recordings']:
                uid = item['uid']
                meta = manifest[uid]
                ref = Path(meta['rttm_filepath'])
                hyp = primary / 'rttm' / (uid + '.rttm')
                assert sha(ref) == item['reference_sha256'] and sha(hyp) == sha(repeat/'rttm'/hyp.name) == item['hypothesis_sha256']
                if uid not in cached_events:
                    wave = sha(Path(meta['audio_filepath']))
                    assert wave == conditioning['recordings'][uid]['raw_audio_sha256']
                    events = defaultdict(list)
                    manual = []
                    sources = {}
                    for name in sorted(annotations.namelist()):
                        if name.startswith('words/'+uid+'.') and name.endswith('.words.xml'):
                            blob = annotations.read(name)
                            sources[name] = hashlib.sha256(blob).hexdigest()
                            for node in ET.fromstring(blob):
                                if node.tag not in ('vocalsound', 'w') or node.get('punc') == 'true':
                                    continue
                                if node.get('starttime') is None or node.get('endtime') is None:
                                    continue
                                span = (seconds(node.attrib['starttime']), seconds(node.attrib['endtime']))
                                if span[1] <= span[0]:
                                    continue
                                events['vocal' if node.tag == 'vocalsound' else 'word'].append(span)
                                manual.append((span, name, node))
                                if node.tag == 'vocalsound':
                                    events['vocal/' + node.attrib['type']].append(span)
                    assert len(sources) == 4 and events['word']
                    for s in masks[uid]['supervisions']:
                        if s['speaker'] == '-1':
                            a = seconds(s['start'])
                            events['unmapped_diarizen'].append((a, a + seconds(s['duration'])))
                    events.setdefault('unmapped_diarizen', [])
                    cached_events[uid] = (wave, sources, events, manual)
                wave, sources, events, manual = cached_events[uid]
                streams = dict(events, forced=[(a,b) for a,b,_ in rttm(ref)])
                output = []
                for unfitted in item['unmatched']:
                    spans = [(a,b) for a,b,label in rttm(hyp) if label == unfitted['label']]
                    result = intersect(dict(streams, track=spans))
                    assert abs(result['total_s'] - unfitted['duration_s']) < 1e-7
                    assert abs(sum(result['during_forced_reference_silence_s'].values()) - unfitted['seconds']['silence']) < 1e-6
                    first = min(spans)
                    first_events = [dict(file=name, tag=node.tag, id=node.get('{http://nite.sourceforge.net/}id'),
                                         event_type=node.get('type'), text=node.text, start_s=float(span[0]), end_s=float(span[1]))
                                    for span, name, node in manual if span[0] < first[1] and span[1] > first[0]]
                    output.append(dict(label=unfitted['label'],first_rttm_span_s=list(map(float,first)),
                                       first_manual_events=first_events,
                                       first_rttm_span=intersect(dict(streams,track=[first])), all_spans=result))
                records[uid] = dict(raw_wave_sha256=wave, manual_xml_sha256=sources, hypothesis_sha256=sha(hyp),reference_sha256=sha(ref),tracks=output)
            measurements[condition['latency']] = records
    assert set(measurements) == {'0.32','0.64','1.04','30.4'}
    data = dict(archive=lock, synthetic_control=control(), aligned_manifest_sha256=sha(mask_path),
                count_evidence_sha256=sha(inputs/'nemo-ami-extra-track-attribution.json'), SDM=measurements,
                scope='Intersections of unmatched tracks with independent annotations on the same clock. Vocal-event types may overlap. Unlabelled time does not establish acoustic silence. The score retains its original forced-alignment reference.')
    out = inputs/'nemo-ami-sdm-manual-event-overlap.json'
    pending = out.with_suffix('.pending')
    pending.write_text(json.dumps(data,indent=2)+'\n')
    pending.replace(out)
    for uid,r in measurements['0.32'].items():
        for t in r['tracks']:
            m = t['all_spans']
            print(uid, t['first_rttm_span_s'], m['during_forced_reference_silence_s'], m['intersection_s']['unmapped_diarizen'])


if __name__ == '__main__':
    main()
