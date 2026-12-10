"""Common speaker-attributed ASR table for the models with a strict official reproduction (no inference).

DiCoW and Dixtral ship the same scoring code (TS-ASR-Whisper `utils/wer_utils.py` is byte-identical in both
repositories; MeetEval concatenated minimum-permutation WER) and both decode with `eval_text_norm: whisper_nsf`.
Their official runs on a shared test manifest are therefore directly comparable once the per-session reference
word counts are shown to be identical, which this script requires before it writes a row.

    python research_baseline/saasr_common.py
"""
import csv
import glob
import json
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
OUT = (BASE / '.artifacts').resolve() / 'outputs'
HERE = Path(__file__).resolve().parent

RUNS = [  # dataset, speaker segments, system, run folder, glob of the per-session score tables
    ('LibriSpeechMix test-clean, 1 speaker (2,620 mixtures)', 'oracle', 'DiCoW v3.3 Turbo', 'dicow-lsmix-1-oracle-ctc-native', 'group-*/attempt-*/decode/exp/*/test_reference/0/all_session_wer.csv'),
    ('LibriSpeechMix test-clean, 1 speaker (2,620 mixtures)', 'oracle', 'Dixtral (QA+Summ fine-tuned)', 'dixtral-asr-torch210-lsmix-1-primary', 'group-*/attempt-*/decode/test_reference/0/all_session_wer.csv'),
    ('LibriSpeechMix test-clean, 1 speaker (2,620 mixtures)', 'DiariZen', 'DiCoW v3.3 Turbo', 'dicow-lsmix-1-diar-direct-ctc-native', 'group-*/attempt-*/decode/exp/*/*/0/all_session_wer.csv'),
    ('LibriSpeechMix test-clean, 2 speakers (2,620 mixtures)', 'oracle', 'DiCoW v3.3 Turbo', 'dicow-lsmix-2-oracle-ctc-native', 'group-*/attempt-*/decode/exp/*/test_reference/0/all_session_wer.csv'),
    ('LibriSpeechMix test-clean, 2 speakers (2,620 mixtures)', 'oracle', 'Dixtral (QA+Summ fine-tuned)', 'dixtral-asr-torch210-lsmix-2-primary', 'group-*/attempt-*/decode/test_reference/0/all_session_wer.csv'),
    ('AMI test SDM (16 meetings, whole meetings)', 'oracle', 'DiCoW v3.3 Turbo', 'dicow-ami-sdm-oracle-ctc-native', 'group-*/attempt-*/decode/exp/*/test_reference/0/all_session_wer.csv'),
    ('AMI test SDM (16 meetings, whole meetings)', 'DiariZen', 'DiCoW v3.3 Turbo', 'dicow-ami-sdm-diar-direct-ctc-native', 'group-*/attempt-*/decode/exp/*/*/0/all_session_wer.csv'),
    ('LibriSpeechMix test-clean, 2 speakers (2,620 mixtures)', 'DiariZen', 'DiCoW v3.3 Turbo', 'dicow-lsmix-2-diar-direct-ctc-native', 'group-*/attempt-*/decode/exp/*/*/0/all_session_wer.csv'),
    ('LibriSpeechMix test-clean, 3 speakers (2,620 mixtures)', 'oracle', 'Dixtral (QA+Summ fine-tuned)', 'dixtral-asr-torch210-lsmix-3-primary', 'group-*/attempt-*/decode/test_reference/0/all_session_wer.csv'),
    ('AMI test IHM-mix (16 meetings, whole meetings)', 'oracle', 'DiCoW v3.3 Turbo', 'dicow-ami-ihm-oracle-ctc-native', 'group-*/attempt-*/decode/exp/*/test_reference/0/all_session_wer.csv'),
    ('AMI test IHM-mix (16 meetings, whole meetings)', 'DiariZen', 'DiCoW v3.3 Turbo', 'dicow-ami-ihm-diar-direct-ctc-native', 'group-*/attempt-*/decode/exp/*/*/0/all_session_wer.csv'),
]
EXPECTED = {'LibriSpeechMix test-clean, 1 speaker (2,620 mixtures)': 2620, 'LibriSpeechMix test-clean, 2 speakers (2,620 mixtures)': 2620,
            'LibriSpeechMix test-clean, 3 speakers (2,620 mixtures)': 2620,
            'AMI test SDM (16 meetings, whole meetings)': 16, 'AMI test IHM-mix (16 meetings, whole meetings)': 16}


def main():
    target = HERE / 'saasr'
    target.mkdir(exist_ok=True)
    summary, detail, lengths = [], [], {}
    for dataset, segments, system, folder, pattern in RUNS:
        sessions = {}
        for path in sorted(glob.glob(str(OUT / folder / pattern))):
            for row in csv.DictReader(open(path)):
                sessions[row['session_id']] = row
        if len(sessions) != EXPECTED[dataset]:
            print('incomplete, not listed:', system, '|', dataset, '|', segments, len(sessions), '/', EXPECTED[dataset])
            continue
        words = {k: int(float(v['cp_length'])) for k, v in sessions.items()}
        if segments == 'oracle':  # identical references and normalisation across systems
            assert lengths.setdefault(dataset, words) == words, (dataset, system)
        errors = sum(float(v['cp_errors']) for v in sessions.values())
        total = sum(words.values())
        entry = dict(dataset=dataset, speaker_segments=segments, system=system, sessions=len(sessions), reference_words=total,
                     cpWER_percent=100 * errors / total, cp_errors=int(errors),
                     cp_insertions=int(sum(float(v['cp_insertions']) for v in sessions.values())),
                     cp_deletions=int(sum(float(v['cp_deletions']) for v in sessions.values())),
                     cp_substitutions=int(sum(float(v['cp_substitutions']) for v in sessions.values())), run_folder=folder)
        if all('tcp_errors' in v for v in sessions.values()):
            entry['tcpWER_percent_5s_collar'] = 100 * sum(float(v['tcp_errors']) for v in sessions.values()) / sum(float(v['tcp_length']) for v in sessions.values())
        else:
            entry['tcpWER_percent_5s_collar'] = ''
        summary.append(entry)
        detail += [dict(dataset=dataset, speaker_segments=segments, system=system, session=k, reference_words=words[k],
                        cp_errors=int(float(v['cp_errors'])), cpWER_percent=100 * float(v['cp_errors']) / max(words[k], 1)) for k, v in sorted(sessions.items())]
        print(f"{entry['cpWER_percent']:7.3f}  {system} | {dataset} | {segments} segments")
    for name, rows in (('summary.csv', summary), ('per_session.csv', detail)):
        with (target / name).open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print('wrote', target, len(summary), len(detail))


if __name__ == '__main__':
    main()
