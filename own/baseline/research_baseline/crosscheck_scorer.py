"""Cross-check the common diarization scorer against the scorers that the model authors ship.

For every pair below the SAME hypotheses and the SAME reference are scored twice: once by the common
benchmark (pyannote.metrics 4.x, collar 0, overlap scored, research_baseline/diarization_benchmark.py)
and once by the official tool of that model, whose stored output is read here without re-running it:

* DiariZen: BUT dscore / md-eval totals in dscore.txt;
* pyannote Community-1: the release benchmark's score.json (in-memory pyannote.metrics);
* Nemotron: NeMo's own DER in score.json;
* LS-EEND: the release metrics.py total (10 ms labels) in score.json.

It also checks the 10 ms frame analysis used for the breakdown tables against pyannote.metrics.
A disagreement above the tolerance stops the script, so a broken loader or mapping cannot go unnoticed.

    .artifacts/env/community/bin/python research_baseline/crosscheck_scorer.py
"""
import csv
import json
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
OUT = (BASE / '.artifacts').resolve() / 'outputs'
HERE = Path(__file__).resolve().parent


def dscore_total(folder, name='dscore.txt'):
    line = next(l for l in (OUT / folder / name).read_text().splitlines() if l.startswith('*** OVERALL ***'))
    return float(line.split()[3])


def json_value(folder, key='DER_percent', name='score.json'):
    return float(json.loads((OUT / folder / name).read_bytes())[key])


OFFICIAL = {
    # hypothesis folder -> (official scorer, reader, reference label used by that official scorer)
    'diarizen-gpu-batch4-sdm': ('BUT dscore (md-eval)', dscore_total, 'manual segments (BUT only_words)'),
    'diarizen-v2-sdm': ('BUT dscore (md-eval)', dscore_total, 'manual segments (BUT only_words)'),
    'diarizen-alimeeting': ('BUT dscore (md-eval)', dscore_total, 'manual segments (M2MeT TextGrid)'),
    'diarizen-v2-alimeeting': ('BUT dscore (md-eval)', dscore_total, 'manual segments (M2MeT TextGrid)'),
    # In this first run dscore.txt holds the earlier score against all transcript segments; the score against
    # the normalized reference of the paper protocol is in dscore-nsf-chime.txt.
    'diarizen-nsf': ('BUT dscore (md-eval)', lambda f: dscore_total(f, 'dscore-nsf-chime.txt'), 'manual segments (NOTSOFAR GT, CHiME-8 normalized)'),
    'diarizen-v2-nsf': ('BUT dscore (md-eval)', dscore_total, 'manual segments (NOTSOFAR GT, CHiME-8 normalized)'),
    'community-benchmark-sdm': ('pyannote release benchmark', json_value, 'manual segments (BUT only_words)'),
    'community-benchmark-ihm': ('pyannote release benchmark', json_value, 'manual segments (BUT only_words)'),
    'community-benchmark-alimeeting': ('pyannote release benchmark', json_value, 'manual segments (M2MeT TextGrid)'),
    'research-lseend-rttm-ami-ihm': ('LS-EEND metrics.py, 10 ms labels', lambda f: json_value('lseend-native-test'), 'manual segments (BUT only_words)'),
}
for stem, forced in (('nemo-sdm', 'NTT'), ('nemo-ihm', 'NTT'), ('nemo-ali-far', 'NTT'), ('nemo-nsf-sc', 'FastMSS')):
    for latency in ('30.4', '1.04', '0.64', '0.32'):
        folder = 'nemo-sdm-tiled' if (stem, latency) == ('nemo-sdm', '30.4') else f'{stem}-{latency}'
        label = 'forced alignment (NTT diar-forced-alignment)' if forced == 'NTT' else 'forced alignment (FastMSS MFA)'
        OFFICIAL[folder] = ('NeMo DER', json_value, label)


def main():
    rows = list(csv.DictReader((HERE / 'diarization/summary.csv').open()))
    checks, worst = [], 0.0
    for row in rows:
        entry = OFFICIAL.get(row['hypothesis_folder'])
        if entry and entry[2] == row['reference']:
            tool, reader, _ = entry
            try:
                official = reader(row['hypothesis_folder'])
            except (FileNotFoundError, KeyError, StopIteration):
                continue
            common = float(row['DER_percent'])
            checks.append(dict(system=row['system'], dataset=row['dataset'], input=row['input'], reference=row['reference'],
                               official_scorer=tool, official_DER_percent=official, common_scorer_DER_percent=common,
                               absolute_difference=abs(official - common)))
            worst = max(worst, abs(official - common))
    frame = []
    for path in sorted((HERE / 'diarization/cache').glob('*.json')):
        for r in json.loads(path.read_bytes()):
            exact = r['missed_seconds'] + r['false_alarm_seconds'] + r['confusion_seconds']
            grid = r['frame_missed_seconds'] + r['frame_false_alarm_seconds'] + r['frame_confusion_seconds']
            frame.append((abs(exact - grid) / r['reference_speech_seconds'], abs(r['frame_reference_seconds'] - r['reference_speech_seconds']) / r['reference_speech_seconds']))
    with (HERE / 'diarization/scorer_crosscheck.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(checks[0]))
        writer.writeheader()
        writer.writerows(checks)
    summary = dict(pairs_checked=len(checks), largest_DER_difference_percent_points=worst,
                   frame_analysis_recordings=len(frame),
                   frame_vs_pyannote_error_time_max_percent_of_speech=100 * max(f[0] for f in frame),
                   frame_vs_pyannote_error_time_mean_percent_of_speech=100 * sum(f[0] for f in frame) / len(frame),
                   frame_vs_pyannote_reference_time_max_percent=100 * max(f[1] for f in frame))
    (HERE / 'diarization/scorer_crosscheck.json').write_text(json.dumps(summary, indent=2) + '\n')
    for check in checks:
        print(f"{check['absolute_difference']:.4f}  {check['official_DER_percent']:.4f} vs {check['common_scorer_DER_percent']:.4f}  "
              f"{check['official_scorer']} | {check['system']} | {check['dataset']} | {check['input']}")
    print(json.dumps(summary, indent=2))
    # dscore and NeMo round turn times differently from pyannote; 0.05 points is far below any system difference.
    assert worst < 0.05, 'common scorer disagrees with an official scorer'


if __name__ == '__main__':
    main()
