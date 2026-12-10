"""Render the common diarization benchmark CSVs as one Markdown page (no scoring, no model inference).

    python research_baseline/make_tables.py
"""
import csv
import json
from collections import OrderedDict
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = HERE / 'diarization'


def read(name):
    return list(csv.DictReader((SOURCE / (name + '.csv')).open()))


def number(value, digits=2):
    return f'{float(value):.{digits}f}'


def main():
    summary = read('summary')
    lines = ['# Common-protocol diarization benchmark', '',
             'Every number on this page is measured here with one scorer (pyannote.metrics DER, collar 0, overlap scored) on the stored '
             'outputs of the official pipelines. None of them is a published number, and none is an official-reproduction result: those '
             'are in `master_evaluation.csv`. Only models with a strict official reproduction are listed. Each block uses the same '
             'recordings, input channel, evaluated region and reference for all systems.', '',
             'Two reference styles are shown because they rank systems differently: forced alignments (the labels Nemotron and OpenBench '
             'score against) and the manual segment annotations (the labels DiariZen and pyannote score against). A system trained on one '
             'style is penalised on the other mainly through missed speech or false alarm, not speaker confusion.', '',
             'LS-EEND is released only as corpus-specific checkpoints. Its AMI checkpoint was trained on 8 kHz headset-mix audio, so the '
             'headset-mix block is its intended condition; the single-distant-microphone row is an out-of-domain input and is shown only '
             'to document that the checkpoint does not transfer (it is not run on NOTSOFAR-1 or AliMeeting).', '']
    blocks = OrderedDict()
    for row in summary:
        blocks.setdefault((row['dataset'], row['input'], row['reference']), []).append(row)
    for (dataset, channel, reference), rows in blocks.items():
        lines += [f'## {dataset}, {channel}', '', f'Reference: {reference}. {rows[0]["recordings"]} recordings, '
                  f'{number(rows[0]["reference_speech_hours"], 1)} h of reference speech.', '',
                  '| System | DER % | Miss % | FA % | Conf % | DER % (collar 0.25) | JER % | Speaker count acc. % | Count MAE |',
                  '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
        for r in rows:
            lines.append(f"| {r['system']} | {number(r['DER_percent'])} | {number(r['missed_percent'])} | {number(r['false_alarm_percent'])} | "
                         f"{number(r['confusion_percent'])} | {number(r['DER_collar025_percent'])} | {number(r['JER_percent'])} | "
                         f"{number(r['speaker_count_accuracy_percent'], 1)} | {number(r['speaker_count_MAE'], 3)} |")
        lines.append('')

    def breakdown(name, key, title, order):
        rows = [r for r in read(name) if 'NOTSOFAR' in r['dataset'] and r['reference'].startswith('forced')]
        values = sorted({r[key] for r in rows}, key=order)
        lines.extend([f'## {title}', '', 'NOTSOFAR-1 eval-small, single channel, forced-alignment reference. Each cell is DER % (miss / false alarm / confusion).', '',
                      '| System | ' + ' | '.join(f'{v} (n={next(r["recordings"] for r in rows if r[key] == v)})' for v in values) + ' |',
                      '|---|' + '---:|' * len(values)])
        for system in OrderedDict.fromkeys(r['system'] for r in rows):
            cells = []
            for v in values:
                match = [r for r in rows if r['system'] == system and r[key] == v]
                cells.append(f"{number(match[0]['DER_percent'], 1)} ({number(match[0]['missed_percent'], 1)} / {number(match[0]['false_alarm_percent'], 1)} / "
                             f"{number(match[0]['confusion_percent'], 1)})" if match else '')
            lines.append(f'| {system} | ' + ' | '.join(cells) + ' |')
        lines.append('')

    breakdown('by_reference_speaker_count', 'reference_speakers', 'Error by number of reference speakers', lambda v: int(v))
    breakdown('by_overlap_ratio', 'recording_overlap_ratio', 'Error by overlap ratio of the recording', lambda v: float(v.split('-')[0]))
    check = json.loads((SOURCE / 'scorer_crosscheck.json').read_text())
    lines += ['## Scorer cross-check', '',
              f"The common scorer was compared with the scorer each model's authors ship on {check['pairs_checked']} system/dataset pairs with the same "
              f"hypotheses and reference (BUT dscore, the pyannote release benchmark, NeMo DER, LS-EEND metrics.py). The largest DER difference is "
              f"{check['largest_DER_difference_percent_points']:.4f} points. The 10 ms frame analysis behind the breakdown tables differs from "
              f"pyannote.metrics by at most {check['frame_vs_pyannote_error_time_max_percent_of_speech']:.2f}% of reference speech time on any recording "
              f"(`diarization/scorer_crosscheck.csv`).", '',
              'More tables: `diarization/by_frame_condition.csv` (errors in single-speaker, overlapped and non-speech frames), '
              '`diarization/missed_speech_by_turn_length.csv`, `diarization/missed_runs_by_length.csv`, `diarization/missed_speakers.csv`, '
              '`diarization/per_recording.csv`.', '']
    (HERE / 'DIARIZATION.md').write_text('\n'.join(lines))
    print('wrote', HERE / 'DIARIZATION.md', len(lines), 'lines')


if __name__ == '__main__':
    main()
