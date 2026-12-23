"""Post-stream scoring. Reference data is never used by the inference modules."""

import re
from collections import defaultdict
from zipfile import ZipFile
import numpy as np
from rapidfuzz.distance import Levenshtein
from scipy.optimize import linear_sum_assignment
from tools.paths import DATA_DIR


def normalize(text):
    return re.findall("[a-z0-9]+(?:'[a-z0-9]+)*", text.lower().replace("’", "'"))


def references(part, meeting, start, frames):
    with ZipFile(DATA_DIR / "references.zip") as z:
        text = z.read(f"{part}/{meeting}.tsv").decode().splitlines()
        turns = z.read(f"{part}/{meeting}.rttm").decode().splitlines()
    words = []
    for row in text:
        a, b, who, word = row.split("\t")
        if start <= (float(a) + float(b)) / 2 < start + frames / 100:
            words.extend((who, w) for w in normalize(word))
    activity = defaultdict(lambda: np.zeros(frames, dtype=bool))
    time = start + (np.arange(frames) + 0.5) / 100
    for row in turns:
        fields = row.split()
        a, duration = map(float, fields[3:5])
        lo, hi = np.searchsorted(time, [a, a + duration])
        if hi > lo:
            activity[fields[7]][lo:hi] = True
    return words, np.array(list(activity.values()), dtype=np.int32).reshape(-1, frames)


def grouped(words):
    groups = defaultdict(list)
    for who, word in words:
        groups[who].append(word)
    return list(groups.values())


def cp_errors(ref, hyp):
    # Every extra stream is matched to an empty transcript. UNK counts as
    # one anonymous stream under cpWER. Report its word count separately.
    a, b = grouped(ref), grouped(hyp)
    n = max(len(a), len(b))
    if not n:
        return 0
    a.extend([[]] * (n - len(a)))
    b.extend([[]] * (n - len(b)))
    cost = np.array([[Levenshtein.distance(x, y) for y in b] for x in a])
    return int(cost[linear_sum_assignment(cost)].sum())


def der(ref, hyp):
    # No collar. Count overlap in speaker frames on a 10 ms midpoint grid.
    overlap = ref @ hyp.astype(np.int32)
    correct = overlap[linear_sum_assignment(overlap, maximize=True)].sum()
    r, h = ref.sum(0), hyp.sum(1)
    miss = np.maximum(r - h, 0).sum()
    fa = np.maximum(h - r, 0).sum()
    confusion = np.minimum(r, h).sum() - correct
    return np.array([miss, fa, confusion]), int(r.sum())


def pct(n, d):
    return f"{100 * n / d:.1f}%" if d else "N/A"


def report(part, meeting, start, transcripts, activities, times):
    frames = 24 * len(next(iter(activities.values())))
    ref, ref_activity = references(part, meeting, start, frames)
    print(
        f"\n{part.upper()} excerpt   {meeting}   {start:.2f}–{start + frames / 100:.2f}s   {len(ref)} reference words"
    )
    print("Branch      cpWER    DER10   Miss     FA     Conf     UNK   p95 ID")
    for name, transcript in transcripts.items():
        hyp = [(s, w) for _, s, text in transcript.words for w in normalize(text)]
        errors, denom = der(ref_activity, np.concatenate(activities[name]))
        print(
            f"{name:10} {pct(cp_errors(ref, hyp), len(ref)):>6}  {pct(errors.sum(), denom):>6}",
            " ".join(f"{pct(n, denom):>6}" for n in errors),
            f"{sum(s == 'UNK' for s, w in hyp):6d}  {np.percentile(times[name], 95):6.1f} ms",
        )
    wer = Levenshtein.distance([w for _, w in ref], [w for _, w in hyp])
    print(
        f"Shared ASR WER {pct(wer, len(ref))}   {len(hyp)} recognized words   p95 ASR {np.percentile(times['asr'], 95):.1f} ms"
    )
