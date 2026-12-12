"""Bind the S=5 CLI differences to the registered same-PCM Kaldi precision control."""
import hashlib
import json
from pathlib import Path

import numpy as np

here = Path(__file__).resolve().parent
root = here.parents[1]
outputs = root / ".artifacts/outputs"
stacks = [outputs / "lseend-paperfaithful-20261202/A", outputs / "lseend-gap-20261202/D2-pipe-control"]


def main():
    report = {}
    for split in ("test", "dev"):
        runs = [base / ("run-" + split + "-S5") for base in stacks]
        scores = [json.loads((r / "score.json").read_bytes()) for r in runs]
        roster = sorted(scores[0]["outputs"])
        assert roster == sorted(scores[1]["outputs"]) and len(roster) == (16 if split == "test" else 18)
        meetings = {}
        for uid in roster:
            logits = []
            hashes = []
            for suite, run in zip(scores, runs):
                p, = (run / "outputs").rglob(uid + ".npy")
                digest = hashlib.sha256(p.read_bytes()).hexdigest()
                assert digest == suite["outputs"][uid]["preds_npy_sha256"]
                hashes.append(digest)
                logits.append(np.load(p, allow_pickle=False))
            a, b = logits
            assert a.shape == b.shape and a.shape[1] == 5
            decisions = [(1 / (1 + np.exp(-v))) > 0.5 for v in logits]
            diffs = np.argwhere(decisions[0] != decisions[1])
            meetings[uid] = dict(frames=len(a), logits_sha256=hashes, changed=[
                dict(frame=int(t), slot=int(k), plain_logit=float(a[t,k]), pipe_logit=float(b[t,k]),
                     plain_active=bool(decisions[0][t,k]), pipe_active=bool(decisions[1][t,k]))
                for t,k in diffs])
        report[split] = dict(meetings=meetings, changed=sum(len(x["changed"]) for x in meetings.values()),
                             der=[s["raw"]["DER_percent"] for s in scores],
                             oracle_sad_der=[s["oracle_sad"]["DER_percent"] for s in scores])
    former = json.loads((root/"evidence/inputs/lseend-gap-20261202.json").read_bytes())
    native, = [r for r in former["hypotheses"] if r["id"]=="G5"]
    assert all(report[k]["changed"]==native["effect_on_DER"]["changed_decisions"][label]
               for k,label in (("test","eval"),("dev","dev")))
    (here/"lseend-reader-decisions.json").write_text(json.dumps(report,indent=1)+"\n")


if __name__=="__main__":
    main()
