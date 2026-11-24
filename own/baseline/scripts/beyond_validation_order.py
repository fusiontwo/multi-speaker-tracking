"""Check both development evaluators with the same two 32 s NOTSOFAR development crops."""
import argparse
import json
from pathlib import Path

import torch

from baselines.beyond_der.run import load_checkpoint
from baselines.beyond_der.train import select_recording, validation
from baselines.beyond_der.train_cached import cache_examples, validate_cached
from evaluation.io import digest, read_jsonl


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--manifest", type=Path, default=Path("results/manifests/sessions.jsonl"))
    p.add_argument("--weights", type=Path, default=Path("checkpoints/beyond_der_local_eda_baseline/averaged.pt"))
    a = p.parse_args()
    sessions = sorted((s for s in read_jsonl(a.manifest) if s["dataset"] == "notsofar" and s["split"] == "dev"), key=lambda s: s["session"])[:2]
    if len(sessions) != 2:
        raise ValueError("Expected two development recordings")
    for s in sessions:
        s["uem"] = [[0., 32.]]
        s["recordings"] = [select_recording(s)]
    torch.set_num_threads(2)
    model, frontend, _ = load_checkpoint(a.weights, "cpu")
    cache, inputs = cache_examples(sessions, frontend)
    report = dict(weights_sha256=digest(a.weights), seed=2026, inputs=inputs, runs={})
    for cached in (True, False):
        for reverse in (False, True):
            order = slice(None, None, -1 if reverse else 1)
            if cached:
                der, rows = validate_cached(model, sessions[order], cache[order], frontend, "cpu", 2026)
            else:
                der, rows = validation(model, sessions[order], frontend, "cpu", 2026)
            report["runs"][f"{'cached' if cached else 'waveform'}_{'reverse' if reverse else 'forward'}"] = dict(
                DER=der, sessions={r["session"]: r for r in rows})
    with a.output.open("x") as f:
        json.dump(report, f, indent=2)


if __name__ == "__main__":
    main()
