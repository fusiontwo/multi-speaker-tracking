"""Direction check against the programme and slot probe at the selected episode's content start."""
import csv
import json
from pathlib import Path
import statistics

HERE = Path(__file__).resolve().parent


def main():
    run = json.loads((HERE / 'metrics.json').read_text())
    episode = Path(run['episode'])
    program = json.loads((episode.parents[2] / 'programs/Bmr031/program.json').read_text())
    assert program['sha256'] == json.loads((episode / 'episode.json').read_text())['program_sha256']
    qc = json.loads((episode / 'qc.json').read_text())
    assert qc['content_start_frame'] == run['content_start_frame']
    bearings = {s['participant']: s['start']['az'] for s in qc['slots']}
    report = {}
    for name in ('phasecoder-raw','phasecoder-causal'):
        path = Path(run['artifact_directory']) / (name + '.csv')
        with path.open() as stream:
            rows = list(csv.DictReader(stream))
        errors, misses = [], 0
        for row in rows:
            start, end = float(row['start_s']), float(row['end_s'])
            touching = set()
            full_lexical = set()
            for participant in program['participants']:
                for a,b,lexical in participant['segments_s']:
                    if a < end and start < b:
                        touching.add(participant['id'])
                    if lexical and a <= start and end <= b:
                        full_lexical.add(participant['id'])
            if len(touching) != 1 or touching != full_lexical:
                continue
            angle = row['azimuth_deg']
            if angle:
                errors.append(abs((float(angle) - bearings[next(iter(touching))] + 180) % 360 - 180))
            else:
                misses += 1
        total = len(errors) + misses
        hits = sum(e <= 10 for e in errors)
        report[name] = dict(eligible=total,emitted=len(errors),abstentions=misses,hits_within_10=hits,
                            conditional_mae_deg=statistics.mean(errors) if errors else None,
                            acc10_all_percent=100*hits/total if total else None)
    print(json.dumps(report,indent=2))


if __name__ == '__main__':
    main()
