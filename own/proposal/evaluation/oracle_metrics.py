"""Score DER, Miss and cpWER on the shared oracle intervals and transcript."""
from collections import defaultdict

import numpy as np
import pandas as pd
from meeteval.wer.wer.cp import cp_word_error_rate
from scipy.optimize import linear_sum_assignment
from whisper_like import EnglishTextNormalizer

from score import GROUPS, MODELS, OUT, bounds, merged


def score_meeting(rows, model):
    """One meeting within one subset. Scoring assignments never modify model IDs."""
    rows = rows.sort_values(["start_time", "end_time", "utterance_id"])
    if np.any(rows.start_time.to_numpy()[1:] < rows.end_time.to_numpy()[:-1]):
        raise ValueError("Oracle scorer requires non-overlapping intervals.")
    ref_streams = defaultdict(list)
    hyp_streams = defaultdict(list)
    shared_time = defaultdict(float)
    missed_seconds = 0.0
    missing = 0
    for row in rows.itertuples(index=False):
        ref_streams[row.speaker].append(row.words)
        if getattr(row, f"{model}_inference_status") != "ok":
            missed_seconds += row.duration
            missing += 1
            continue
        predicted = getattr(row, f"{model}_predicted_speaker")
        hyp_streams[predicted].append(row.words)
        shared_time[row.speaker, predicted] += row.duration

    # With one oracle interval per decision, intersection time is its exact duration.
    overlap = np.array([[shared_time[r, h] for h in hyp_streams] for r in ref_streams])
    row_ids, col_ids = linear_sum_assignment(overlap, maximize=True)
    matched_seconds = overlap[row_ids, col_ids].sum()
    seconds = rows.duration.sum()
    confused_seconds = max(0.0, round(seconds - missed_seconds - matched_seconds, 6))
    # There is no hypothesis outside the scored reference intervals.
    false_alarm_seconds = 0.0
    cp = cp_word_error_rate(
        {k: " ".join(v) for k, v in ref_streams.items()},
        {k: " ".join(v) for k, v in hyp_streams.items()},
        reference_sort=False, hypothesis_sort=False,
    )
    return dict(n=len(rows), reference_seconds=seconds, missed_utterances=missing,
                missed_seconds=missed_seconds, confused_seconds=confused_seconds,
                false_alarm_seconds=false_alarm_seconds,
                der_seconds=missed_seconds + confused_seconds + false_alarm_seconds,
                reference_words=cp.length, empty_text_utterances=int(rows.words.eq("").sum()),
                edits=cp.errors, insertions=cp.insertions, deletions=cp.deletions,
                substitutions=cp.substitutions)


METRICS = {
    "DER": ("der_seconds", "reference_seconds"),
    "Miss": ("missed_seconds", "reference_seconds"),
    "cpWER": ("edits", "reference_words"),
}


def summarize(details, meetings):
    rng = np.random.default_rng(20261203)
    draws = rng.multinomial(len(meetings), np.full(len(meetings), 1 / len(meetings)), 10000)
    summary = []
    for (group, model), part in details.groupby(["group", "model"], sort=False):
        aligned = part.set_index("meeting_id").reindex(meetings, fill_value=0)
        for metric, (num, den) in METRICS.items():
            numerator, denominator = aligned[num].sum(), aligned[den].sum()
            weights = draws @ aligned[den].to_numpy()
            valid = weights > 0
            boots = 100 * (draws[valid] @ aligned[num].to_numpy()) / weights[valid]
            low, high = bounds(boots)
            summary.append(dict(group=group, model=model, metric=metric, n=part.n.sum(),
                                meetings=len(part), numerator=numerator, denominator=denominator,
                                unit="words" if metric == "cpWER" else "seconds",
                                rate=100 * numerator / denominator if denominator else np.nan,
                                low=low, high=high, bootstrap_valid=valid.sum()))
    return pd.DataFrame(summary)


def score_oracle_metrics(data, output, models=MODELS):
    normalize = EnglishTextNormalizer()
    data = data.assign(words=data.text.map(normalize))
    details = []
    for group, flag in GROUPS.items():
        for mid, part in data[data[flag].eq(1)].groupby("meeting_id"):
            for model in models:
                details.append(dict(group=group, meeting_id=mid, model=model,
                                    **score_meeting(part, model)))
    details = pd.DataFrame(details)
    details.to_csv(output / "oracle_metrics_by_meeting.csv", index=False)
    summary = summarize(details, sorted(data.meeting_id.unique()))
    summary.to_csv(output / "oracle_metrics.csv", index=False)
    overall = summary.loc[summary.group.eq("All")].pivot(index="metric", columns="model", values="rate")
    print(overall.loc[:, list(models)])


if __name__ == "__main__":
    score_oracle_metrics(merged(), OUT)
