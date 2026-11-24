"""Independently verify integer certificates from words in reverse time order."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from rapidfuzz.distance import Levenshtein


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check(manifest, predictions, assignments, certificate):
    proof = json.loads(certificate.read_text())
    feasible = json.loads(assignments.read_text())
    sessions = {r["session"]:r for r in map(json.loads,manifest.read_text().splitlines()) if r["dataset"] == "libricss"}
    if (len(sessions)!=60 or sessions.keys()!=proof["meetings"].keys() or sessions.keys()!=feasible["sessions"].keys()
            or sha(assignments)!=proof["input_receipt_sha256"]):
        raise ValueError("Different assignments or LibriCSS cohort")
    sums = Counter()
    checked = {}
    for sid, session in sorted(sessions.items(), reverse=True):
        hypothesis = predictions / (sid+".json")
        reference = Path(session["recordings"][0]["audio_paths"][0]).parents[1]/"transcription/meeting_info.txt"
        bound = proof["meetings"][sid]
        example = feasible["sessions"][sid]
        if (sha(hypothesis)!=bound["hypothesis_sha256"] or sha(reference)!=bound["reference_sha256"]
                or bound["reference_sha256"]!=example["reference_sha256"] or bound["hypothesis_sha256"]!=example["hypothesis_sha256"]):
            raise ValueError(f"Different source at {sid}")
        ref = defaultdict(list)
        with reference.open() as stream:
            for row in sorted(csv.DictReader(stream,delimiter="\t"),key=lambda r:float(r["start_time"])):
                ref[row["speaker"]].extend(row["transcription"].upper().split())
        chunks = [r["text"].upper().split() for r in sorted(json.loads(hypothesis.read_text())["segments"],key=lambda r:r["start"])]
        prices = bound["certificate"]["prices"]
        scale = bound["certificate"]["denominator"]
        if scale!=8 or any(type(p)!=int for p in prices) or len(prices)!=len(chunks):
            raise ValueError("Different price vector")
        hyp = defaultdict(list)
        for speaker, tokens in zip(example["scoring_assignment"], chunks, strict=True):
            hyp[speaker].extend(tokens)
        upper = sum(Levenshtein.distance(ref[s],hyp[s]) for s in ref.keys() | hyp.keys())
        ref_bag = Counter(w for words in ref.values() for w in words)
        hyp_bag = Counter(w for words in chunks for w in words)
        lexical = max((ref_bag-hyp_bag).total(),(hyp_bag-ref_bag).total())
        value = -sum(prices)
        # The past and future hypotheses are interchangeable after reversing each stream.
        # Work directly on word strings. No shared token dictionary or JIT implementation.
        for tokens in ref.values():
            backward = np.array(tokens[::-1])
            deletes = scale*np.arange(len(tokens)+1)
            state = deletes.copy()
            for price, chunk in zip(reversed(prices),reversed(chunks),strict=True):
                include = state.copy()
                for token in reversed(chunk):
                    previous = include
                    include = previous + scale
                    include[1:] = np.minimum(include[1:], previous[:-1]+scale*(backward!=token))
                    include = deletes + np.minimum.accumulate(include-deletes)
                state = np.minimum(state, include+price)
            value += int(state[-1])
        lower = max(lexical, -((-value)//scale))
        words = ref_bag.total()
        if ((value, lexical, lower, upper, words) != (bound["certificate"]["numerator"], bound["lexical_floor"],
                bound["lower"], bound["upper"], bound["words"]) or lower>upper):
            raise ValueError(f"Edit bounds differ at {sid}")
        checked[sid] = dict(words=words, lower=lower, upper=upper)
        sums.update(checked[sid])
    if any(proof[k]!=v for k,v in sums.items()):
        raise ValueError("Different corpus sum")
    return dict(certificate_sha256=sha(certificate), manifest_sha256=sha(manifest), python=sys.version,
                environment=sys.prefix, numpy=np.__version__, solver_source_sha256=sha(Path(__file__)),
                **sums, meetings=checked)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("manifest","predictions","assignments","certificate","output"):
        p.add_argument(key,type=Path)
    a=p.parse_args()
    result=check(a.manifest,a.predictions,a.assignments,a.certificate)
    with a.output.open("x") as f:
        json.dump(result,f,indent=2)
        f.write("\n")
    print(result["words"], result["lower"], result["upper"])
