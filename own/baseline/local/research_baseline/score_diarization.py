"""Score every stored diarization hypothesis of a dataset against ONE reference with ONE scorer.

The published numbers of the baselines are not mutually comparable: the papers score against
different annotations (BUT only_words RTTMs for DiariZen and pyannote, NVIDIA forced alignments
for Nemotron, frame labels for LS-EEND). This tool re-reads the per-recording RTTMs that the
official pipelines wrote and scores all systems on the same recordings, the same evaluated
regions, the same reference and the same metric (pyannote.metrics DER, collar 0, overlap scored).

It never runs a model. Run it with an environment that has pyannote.metrics, for example
    .artifacts/env/community/bin/python research_baseline/score_diarization.py
"""
import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

from pyannote.core import Annotation, Segment, Timeline
from pyannote.metrics.diarization import DiarizationErrorRate, JaccardErrorRate

BASE = Path(__file__).resolve().parents[1]
ROOT = (BASE / '.artifacts').resolve()
OUT = ROOT / 'outputs'
HERE = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_rttm(path, rename=None):
    """Return {uri: Annotation}. Labels are kept as strings prefixed by their recording."""
    found = defaultdict(Annotation)
    for line in Path(path).read_text().splitlines():
        part = line.split()
        if len(part) < 8 or part[0] != 'SPEAKER':
            continue
        uri = rename(part[1]) if rename else part[1]
        start, duration = float(part[3]), float(part[4])
        if duration <= 0:
            continue
        found[uri][Segment(start, start + duration), len(found[uri])] = part[7]
    return found


def read_many(paths, rename=None):
    merged = {}
    for path in paths:
        for uri, annotation in read_rttm(path, rename).items():
            assert uri not in merged, (uri, path)
            annotation.uri = uri
            merged[uri] = annotation
    return merged


def community_json(folder):
    """The release benchmark writes speakers already mapped to reference names, and an unmatched
    speaker keeps an integer. Keep the JSON type so that the integer 3 and the string "3" stay apart."""
    found = {}
    for path in sorted(Path(folder).glob('*.test/json/*.json')):
        annotation = Annotation(uri=path.stem)
        for index, turn in enumerate(json.loads(path.read_bytes())['diarization']):
            if turn['end'] > turn['start']:
                annotation[Segment(turn['start'], turn['end']), index] = f"{type(turn['speaker']).__name__}:{turn['speaker']}"
        found[path.stem] = annotation
    return found


def uem_file(path, rename=None):
    regions = defaultdict(Timeline)
    for line in Path(path).read_text().splitlines():
        part = line.split()
        if len(part) >= 4:
            regions[rename(part[0]) if rename else part[0]].add(Segment(float(part[2]), float(part[3])))
    return {uri: timeline.support() for uri, timeline in regions.items()}


def nsf_names():
    rows = json.loads((ROOT / 'data/diarization-benchmarks/nsf/manifest.json').read_bytes())
    return {r['chime8_session']: r['uid'] for r in rows}, {r['uid']: r['frames'] / 16000 for r in rows}


def datasets():
    ami_recipe = ROOT / 'src/diarizen/recipes/diar_ssl/data/AMI_AliMeeting_AISHELL4/test'
    ami_uem = uem_file(OUT / 'community-benchmark-sdm/protocol/test.uem')
    chime, nsf_seconds = nsf_names()
    nsf_uem = {uid: Timeline([Segment(0, seconds)]) for uid, seconds in nsf_seconds.items()}
    ali_rows = [line.split() for line in (ami_recipe / 'AliMeeting/all.uem').read_text().splitlines()]
    ali_uem = {r[0]: Timeline([Segment(float(r[2]), float(r[3]))]) for r in ali_rows}
    short = lambda uri: '_'.join(uri.split('_')[:2])  # R8002_M8002_MS802 -> R8002_M8002
    return {
        'ami-test': dict(
            recordings=16, uem=ami_uem,
            references={
                'BUT-only_words': lambda: read_many([ami_recipe / 'AMI/rttm']),
                'NVIDIA-forced': lambda: read_many(sorted((ROOT / 'src/forced/AMI/test').glob('*.rttm'))),
            }),
        'notsofar1-eval-small': dict(
            recordings=160, uem=nsf_uem,
            references={
                'NOTSOFAR-GT-DiariZen-prep': lambda: read_many(sorted((ROOT / 'data/diarization-benchmarks/nsf').glob('*.rttm'))),
                'NVIDIA-forced': lambda: read_many(sorted((ROOT / 'data/nsf-forced/eval').glob('*.rttm')), rename=lambda u: chime.get(u, u)),
            }),
        'alimeeting-test-far': dict(
            recordings=20, uem={short(k): v for k, v in ali_uem.items()},
            references={
                'M2MeT-TextGrid-DiariZen-prep': lambda: read_many([ami_recipe / 'AliMeeting/rttm'], rename=short),
                'NVIDIA-forced': lambda: read_many(sorted((ROOT / 'src/forced/AliMeeting/Test_Ali_far').glob('*.rttm')), rename=short),
            }),
    }, chime, short


def systems(chime, short):
    def flat(folder, rename=None):
        return lambda: read_many(sorted((OUT / folder).glob('*.rttm')), rename)

    def nemo(folder, rename=None):
        return lambda: read_many(sorted((OUT / folder / 'rttm').glob('*.rttm')), rename)

    table = []
    add = lambda system, dataset, channel, folder, loader: table.append(
        dict(system=system, dataset=dataset, input=channel, folder=folder, load=loader))
    # AMI test, single distant microphone (Array1-01)
    add('pyannote Community-1', 'ami-test', 'SDM Array1-01', 'community-benchmark-sdm', lambda: community_json(OUT / 'community-benchmark-sdm'))
    add('DiariZen WavLM-L s80 (2-spk overlap)', 'ami-test', 'SDM Array1-01', 'diarizen-gpu-batch4-sdm', flat('diarizen-gpu-batch4-sdm'))
    add('DiariZen WavLM-L s80 v2 (4-spk overlap)', 'ami-test', 'SDM Array1-01', 'diarizen-v2-sdm', flat('diarizen-v2-sdm'))
    for latency, folder in (('30.4 s', 'nemo-sdm-tiled'), ('1.04 s', 'nemo-sdm-1.04'), ('0.64 s', 'nemo-sdm-0.64'), ('0.32 s', 'nemo-sdm-0.32')):
        add(f'Nemotron 3 streaming ({latency})', 'ami-test', 'SDM Array1-01', folder, nemo(folder))
    # AMI test, headset mix
    add('pyannote Community-1', 'ami-test', 'IHM Mix-Headset', 'community-benchmark-ihm', lambda: community_json(OUT / 'community-benchmark-ihm'))
    add('DiariZen WavLM-L s80 (2-spk overlap)', 'ami-test', 'IHM Mix-Headset', 'diarizen-dicow-ihm', flat('diarizen-dicow-ihm'))
    for latency in ('30.4', '1.04', '0.64', '0.32'):
        add(f'Nemotron 3 streaming ({latency} s)', 'ami-test', 'IHM Mix-Headset', f'nemo-ihm-{latency}', nemo(f'nemo-ihm-{latency}'))
    # NOTSOFAR-1 eval-small, single channel (ch0 of each device session)
    add('pyannote Community-1', 'notsofar1-eval-small', 'SC ch0', 'research-community-nsf', flat('research-community-nsf'))
    add('DiariZen WavLM-L s80 (2-spk overlap)', 'notsofar1-eval-small', 'SC ch0', 'diarizen-nsf', flat('diarizen-nsf'))
    add('DiariZen WavLM-L s80 v2 (4-spk overlap)', 'notsofar1-eval-small', 'SC ch0', 'diarizen-v2-nsf', flat('diarizen-v2-nsf'))
    for latency in ('30.4', '1.04', '0.64', '0.32'):
        add(f'Nemotron 3 streaming ({latency} s)', 'notsofar1-eval-small', 'SC ch0', f'nemo-nsf-sc-{latency}',
            nemo(f'nemo-nsf-sc-{latency}', rename=lambda u: chime.get(u, u)))
    # AliMeeting test, far-field array
    add('pyannote Community-1', 'alimeeting-test-far', 'far microphone 1', 'community-benchmark-alimeeting',
        lambda: {short(k): v for k, v in community_json(OUT / 'community-benchmark-alimeeting').items()})
    add('DiariZen WavLM-L s80 (2-spk overlap)', 'alimeeting-test-far', 'far microphone 1', 'diarizen-alimeeting', flat('diarizen-alimeeting', short))
    add('DiariZen WavLM-L s80 v2 (4-spk overlap)', 'alimeeting-test-far', 'far microphone 1', 'diarizen-v2-alimeeting', flat('diarizen-v2-alimeeting', short))
    for latency in ('30.4', '1.04', '0.64', '0.32'):
        add(f'Nemotron 3 streaming ({latency} s)', 'alimeeting-test-far', 'far microphone 1', f'nemo-ali-far-{latency}', nemo(f'nemo-ali-far-{latency}', short))
    return table


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=HERE / 'diarization')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    sets, chime, short = datasets()
    summary, detail = [], []
    for dataset, spec in sets.items():
        references = {name: load() for name, load in spec['references'].items()}
        for name, reference in references.items():
            assert len(reference) == spec['recordings'], (dataset, name, len(reference))
        for system in (s for s in systems(chime, short) if s['dataset'] == dataset):
            if not (OUT / system['folder']).is_dir():
                continue
            hypotheses = system['load']()
            if set(hypotheses) != set(next(iter(references.values()))):
                print('incomplete, skipped:', system['system'], dataset, system['input'], len(hypotheses), flush=True)
                continue
            for name, reference in references.items():
                der = DiarizationErrorRate(collar=0.0, skip_overlap=False)
                jer = JaccardErrorRate(collar=0.0, skip_overlap=False)
                correct_count = absolute_count = 0
                for uri in sorted(reference):
                    region = spec['uem'][uri]
                    parts = der(reference[uri], hypotheses[uri], uem=region, detailed=True)
                    jaccard = jer(reference[uri], hypotheses[uri], uem=region)
                    truth = len(reference[uri].crop(region).labels())
                    guess = len(hypotheses[uri].crop(region).labels())
                    correct_count += truth == guess
                    absolute_count += abs(truth - guess)
                    detail.append(dict(dataset=dataset, input=system['input'], system=system['system'], reference=name, recording=uri,
                                       DER_percent=100 * parts['diarization error rate'], JER_percent=100 * jaccard,
                                       reference_speech_seconds=parts['total'], missed_seconds=parts['missed detection'],
                                       false_alarm_seconds=parts['false alarm'], confusion_seconds=parts['confusion'],
                                       reference_speakers=truth, hypothesis_speakers=guess))
                total = der[:]
                seconds = total['total']
                summary.append(dict(dataset=dataset, input=system['input'], system=system['system'], reference=name,
                                    recordings=len(reference), DER_percent=100 * abs(der), JER_percent=100 * abs(jer),
                                    missed_percent=100 * total['missed detection'] / seconds,
                                    false_alarm_percent=100 * total['false alarm'] / seconds,
                                    confusion_percent=100 * total['confusion'] / seconds,
                                    reference_speech_seconds=seconds,
                                    speaker_count_accuracy_percent=100 * correct_count / len(reference),
                                    speaker_count_MAE=absolute_count / len(reference),
                                    hypothesis_folder=system['folder']))
                print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in summary[-1].items()}, flush=True)
    for name, rows in (('summary.csv', summary), ('per_recording.csv', detail)):
        with (args.output / name).open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print('wrote', args.output, len(summary), len(detail))


if __name__ == '__main__':
    main()
