"""Bound the best whole-segment speaker reassignment on the frozen LibriCSS hypotheses."""
import argparse
import csv
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from numba import njit

from evaluation.io import digest, read_jsonl
from evaluation.rebuild.benchmark import registered_ids

SCALE = 8


@njit
def optional_edits(ref, words, stops, prices):
    """Minimize integer edit cost plus segment prices and recover one minimizing subset."""
    length = len(ref) + 1
    costs = np.arange(length) * SCALE
    previous = np.empty((len(stops), length), np.int64)
    selected = np.zeros((len(stops), length), np.bool_)
    start = 0
    for segment in range(len(stops)):
        offset = np.arange(length)
        take = costs.copy()
        for word in words[start:stops[segment]]:
            old_left, origin_left = take[0], offset[0]
            take[0] += SCALE
            for j in range(1, length):
                old, origin = take[j], offset[j]
                best = old_left + SCALE * (word != ref[j-1])
                parent = origin_left
                if old + SCALE < best:
                    best, parent = old + SCALE, origin
                if take[j-1] + SCALE < best:
                    best, parent = take[j-1] + SCALE, offset[j-1]
                take[j], offset[j] = best, parent
                old_left, origin_left = old, origin
        for j in range(length):
            if take[j] + prices[segment] < costs[j]:
                costs[j] = take[j] + prices[segment]
                selected[segment, j] = True
                previous[segment, j] = offset[j]
            else:
                previous[segment, j] = j
        start = stops[segment]
    end = len(ref)
    chosen = np.empty(len(stops), np.int64)
    for i in range(len(stops)-1, -1, -1):
        chosen[i] = selected[i, end]
        end = previous[i, end]
    return costs[-1], chosen


def verify_cost(ref, chunks, prices):
    """An independent vectorized recurrence evaluates the certificate without backtracking."""
    axis = SCALE * np.arange(len(ref)+1)
    total = axis.copy()
    for tokens, price in zip(chunks, prices, strict=True):
        take = total.copy()
        for token in tokens:
            # Diagonal and insertion transitions, followed by all possible reference deletions.
            fresh = take + SCALE
            fresh[1:] = np.minimum(fresh[1:], take[:-1] + SCALE * (ref != token))
            take = axis + np.minimum.accumulate(fresh - axis)
        total = np.minimum(total, take + price)
    return int(total[-1])


def certificate(refs, chunks, upper, rounds=16):
    stops = np.cumsum([len(t) for t in chunks], dtype=np.int64)
    words = np.concatenate(chunks)
    prices = np.zeros(len(chunks), dtype=np.int64)
    best, chosen_prices = -1, None
    for i in range(rounds):
        value = -int(prices.sum())
        usage = np.zeros_like(prices)
        for ref in refs:
            cost, included = optional_edits(ref, words, stops, prices)
            value += cost
            usage += included
        if value > best:
            best, chosen_prices = value, prices.copy()
        if value == SCALE * upper or np.all(usage == 1):
            break
        prices += max(1, SCALE // (1 + i // 3)) * (usage - 1)
    independent = sum(verify_cost(r, chunks, chosen_prices) for r in refs) - int(chosen_prices.sum())
    if independent != best or best > upper * SCALE:
        raise ValueError("The certificate disagrees with the independent recurrence or a feasible assignment")
    return dict(numerator=best, denominator=SCALE, minimum_integer_errors=-(int(-best)//SCALE),
                prices=chosen_prices.tolist(), iterations=i+1)


def measure(manifest, folder, previous):
    src = json.loads(previous.read_text())
    audio = {r["session"]: Path(r["recordings"][0]["audio_paths"][0]) for r in read_jsonl(manifest) if r["dataset"]=="libricss"}
    if audio.keys() != registered_ids("libricss") or src["sessions"].keys()!=audio.keys() or len(audio)!=60:
        raise ValueError("Expected the sixty original meetings")
    report = {}
    for sid, item in sorted(src["sessions"].items()):
        pred = folder / (sid + ".json")
        reference = audio[sid].parents[1] / "transcription/meeting_info.txt"
        if digest(pred)!=item["hypothesis_sha256"] or digest(reference)!=item["reference_sha256"]:
            raise ValueError(f"Transcript changed: {sid}")
        vocab = {}
        def encode(text):
            return [vocab.setdefault(token, len(vocab)) for token in text.upper().split()]
        ref = defaultdict(list)
        with reference.open() as stream:
            for row in sorted(csv.DictReader(stream, delimiter="\t"), key=lambda r:float(r["start_time"])):
                ref[row["speaker"]].extend(encode(row["transcription"]))
        segments = sorted(json.loads(pred.read_text())["segments"], key=lambda r:r["start"])
        chunks = [np.array(encode(r["text"]), dtype=np.int64) for r in segments]
        refs = [np.array(tokens, dtype=np.int64) for tokens in ref.values()]
        if sum(map(len, refs)) != item["words"]:
            raise ValueError("Reference token count changed")
        proof = certificate(refs, chunks, item["reassigned_errors"])
        lower = max(proof["minimum_integer_errors"], item["lexical_floor"])
        report[sid] = dict(reference_sha256=digest(reference), hypothesis_sha256=digest(pred),
                           words=item["words"], segments=len(segments), lower=lower, upper=item["reassigned_errors"],
                           lexical_floor=item["lexical_floor"], certificate=proof)
    totals={key:sum(r[key] for r in report.values()) for key in ("lower","upper","words","segments")}
    return dict(**totals, lower_percent=100*totals["lower"]/totals["words"], upper_percent=100*totals["upper"]/totals["words"],
                original_errors=src["original_errors"], input_receipt_sha256=digest(previous), meetings=report,
                source_sha256=digest(__file__), scope="Post-scoring bound with decoded words and segment boundaries and time order fixed. "
                "For each reference speaker choose any subset of whole hypotheses. The sum of the independently minimized edit distances "
                "plus chosen segment prices, minus the price of each segment once, lower-bounds every feasible assignment. "
                "An extra all-insertion speaker cannot improve the minimum: merging it in time order into a reference speaker costs "
                "at most its word count. All costs use integer eighths. Upper bound from a feasible greedy reassignment.")


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("manifest","predictions","previous","output"):
        p.add_argument(key,type=Path)
    a=p.parse_args()
    result=measure(a.manifest,a.predictions,a.previous)
    with a.output.open("x") as f:
        json.dump(result,f,indent=2)
        f.write("\n")
    print({k:v for k,v in result.items() if k not in ("scope","meetings")})
