"""Compare the published LibriCSS control with the saved, fixed-decoder test results."""
import csv
import json
from pathlib import Path

from evaluation.io import digest, read_jsonl


def main():
    # Columns are in the order printed in SpatialNet Table VII.
    published = {
        '0S': (11.8, 5.5, 5.6), '0L': (11.7, 5.5, 5.4),
        'OV10': (18.8, 5.8, 5.6), 'OV20': (27.2, 6.7, 5.9),
        'OV30': (35.6, 7.8, 6.5), 'OV40': (43.3, 8.6, 6.9),
    }
    source = Path('results/metrics/spatialnet_thousand_updates_libricss/all')
    paper = Path('docs/papers/spatialnet.pdf')
    summary = json.loads((source/'summary.json').read_text())
    records = source/'utterances.jsonl'
    if summary['training_updates'] != 1000 or summary['ledger_sha256'] != digest(records):
        raise ValueError('Different intermediate checkpoint or test predictions')
    rows = read_jsonl(records)
    if (len({r['native_utterance_id'] for r in rows}) != len(rows) or len(rows) != 4479
            or {r['condition'] for r in rows} != published.keys()
            or {r['split'] for r in rows} != {'test'}):
        raise ValueError('Different LibriCSS test cohort')
    table = []
    for condition, (raw, small, large) in published.items():
        cohort = [r for r in rows if r['condition'] == condition]
        words = sum(r['reference_words'] for r in cohort)
        raw_errors = sum(r['raw_errors'] for r in cohort)
        estimated_errors = sum(r['stream_errors'][r['oracle_stream']] for r in cohort)
        scores = summary['conditions'][condition]
        if (words, raw_errors, estimated_errors) != (scores['words'], scores['raw_errors'], scores['separated_errors']):
            raise ValueError('Different per-condition edit counts')
        raw_wer = 100 * raw_errors / words
        table.append(dict(condition=condition, utterances=len(cohort), words=words,
                          paper_raw_WER_pct=raw, local_raw_edits=raw_errors, local_raw_WER_pct=raw_wer,
                          local_minus_paper_raw_pp=raw_wer-raw,
                          paper_small_WER_pct=small, paper_large_WER_pct=large,
                          local_small_1000_update_edits=estimated_errors,
                          local_small_1000_update_WER_pct=100*estimated_errors/words,
                          paper_table='VII', paper_pdf_sha256=digest(paper),
                          prediction_ledger_sha256=summary['ledger_sha256']))
    out = Path('results/tables/spatialnet_libricss_paper_table_vii.csv')
    with out.with_suffix('.tmp').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=table[0])
        writer.writeheader()
        writer.writerows(table)
    out.with_suffix('.tmp').replace(out)


if __name__ == '__main__':
    main()
