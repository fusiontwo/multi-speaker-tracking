"""Score a completed frontier run and stage all six figures for publication."""
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from prompts import BASE, ROOT, KEY, SCHEMA, inputs, sha

sys.path.insert(0, str(ROOT / "evaluation"))
from oracle_metrics import score_oracle_metrics
from plot import FRONTIER_LABELS, render
from score import GROUPS, MODELS, bounds, diagnostics, merged, stats


def paired_comparison(rows):
    meetings = sorted(rows.meeting_id.unique())
    draws = np.random.default_rng(20261203).multinomial(
        len(meetings), np.ones(len(meetings)) / len(meetings), 10_000)
    records = []
    for group, flag in GROUPS.items():
        part = rows.loc[rows[flag] == 1, ["meeting_id", "L", "Astra"]].copy()
        part["change"] = part.Astra.astype(int) - part.L.astype(int)
        by_meeting = part.groupby("meeting_id").change.agg(["sum", "size"]).reindex(meetings, fill_value=0)
        denominators = draws @ by_meeting["size"].to_numpy()
        changes = np.divide(100 * (draws @ by_meeting["sum"].to_numpy()), denominators,
                            out=np.full(len(draws), np.nan), where=denominators > 0)
        low, high = bounds(changes)
        records.append(dict(group=group, n=len(part), qwen30b_sae=100*part.L.mean(),
                            frontier_sae=100*part.Astra.mean(), change_pp=100*part.change.mean(),
                            low=low, high=high, corrected=int((part.L & ~part.Astra).sum()),
                            newly_wrong=int((~part.L & part.Astra).sum())))
    return pd.DataFrame(records)


def main():
    raw_dir = BASE / "results"
    receipt = json.loads((raw_dir / "receipt.json").read_text())
    _, requests = inputs()
    rows = merged(write_joined=False)
    prediction_file = raw_dir / "predictions.csv"
    preds = pd.read_csv(prediction_file, keep_default_na=False)
    raw = [json.loads(line) for line in (raw_dir / "details.jsonl").read_text().splitlines()]
    baseline_path = BASE.parent / "comparison-30b/results/30b"
    old = pd.read_csv(baseline_path / "predictions.csv", keep_default_na=False)
    hashes = [json.loads(line)["prompt_sha256"] for line in (baseline_path / "details.jsonl").read_text().splitlines()]
    assert list(preds) == SCHEMA and preds[KEY].equals(rows[KEY]) and old[KEY].equals(rows[KEY])
    assert np.isfinite(preds.inference_time).all() and (preds.inference_time >= 0).all()
    assert receipt["total"] == len(rows) == len(raw) == len(requests)
    assert Counter(preds.inference_status) == receipt["counts"]
    assert sha(prediction_file.read_bytes()) == receipt["predictions_sha256"]
    assert sha((raw_dir / "details.jsonl").read_bytes()) == receipt["details_sha256"]
    assert receipt["model"] == "gpt-6.2-astra"
    assert len({r["thread_id"] for r in raw}) == len(rows)
    assert len({r["turn_id"] for r in raw}) == len(rows)
    for r, p, (key, content, roster, reference_hash), previous in zip(raw, preds.itertuples(), requests, hashes, strict=True):
        assert all(r[k] == key[k] for k in KEY)
        assert r["reference_prompt_sha256"] == reference_hash == previous
        assert r["content_sha256"] == sha(content.encode())
        assert r["response"].strip() == p.predicted_speaker
        assert r["inference_status"] == p.inference_status
        assert (p.inference_status == "ok") == (p.predicted_speaker in roster)
        assert r["model"] == receipt["model"] and r["effort"] == "max"
        assert "userMessage" in r["item_types"] and "agentMessage" in r["item_types"]
        assert set(r["item_types"]) <= {"userMessage", "agentMessage", "reasoning"}
        assert 0 <= max(r["used_percent_before"]) < 95
    for col in SCHEMA[len(KEY):]:
        rows[f"L_{col}"] = old[col]
        rows[f"Astra_{col}"] = preds[col]
    rows["L"] = (old.inference_status != "ok") | (old.predicted_speaker != rows.speaker)
    rows["Astra"] = (preds.inference_status != "ok") | (preds.predicted_speaker != rows.speaker)
    out = ROOT / "evaluation/results/lsv-frontier"
    out.mkdir(parents=True, exist_ok=True)
    model_columns = [column for model in FRONTIER_LABELS for column in rows
                     if column == model or column.startswith(f"{model}_")]
    rows.to_csv(out / "joined.csv", columns=[*rows.columns.drop(model_columns), *model_columns], index=False)
    paired_comparison(rows).to_csv(out / "paired_vs_30b.csv", index=False)
    # Keep the original subtraction direction for the signed contrasts.
    stats(rows, out, FRONTIER_LABELS, contrast_models=(*MODELS, "Astra"))
    sources = {"L": baseline_path, "Astra": raw_dir, "S": ROOT/"spatial-only/results", "V": ROOT/"acoustic-only/results"}
    diagnostics(rows, out, {model: sources[model] for model in FRONTIER_LABELS})
    score_oracle_metrics(rows, out, FRONTIER_LABELS)
    for name in ["metrics.csv", "oracle_metrics.csv", "oracle_metrics_by_meeting.csv"]:
        before = pd.read_csv(ROOT / "evaluation/results/lsv-30b" / name)
        current = pd.read_csv(out / name)
        pd.testing.assert_frame_equal(before, current[current.model != "Astra"].reset_index(drop=True))
    overlaps = pd.read_csv(out / "error_overlap.csv")
    previous = pd.read_csv(ROOT / "evaluation/results/lsv-30b/error_overlap.csv")
    baseline_pairs = overlaps.first_model.isin(MODELS) & overlaps.second_model.isin(MODELS)
    pd.testing.assert_frame_equal(previous, overlaps.loc[baseline_pairs, previous.columns].reset_index(drop=True))
    render(out, raw_dir / "figures", FRONTIER_LABELS)


if __name__ == "__main__":
    main()
