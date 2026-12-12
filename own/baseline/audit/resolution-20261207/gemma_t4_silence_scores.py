"""Replay both T4 scorers on already scored, immutable substitute-model predictions."""
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

here = Path(__file__).resolve().parent
root = here.parents[1]
scripts = root / "recipes/phasecoder_llm_20261202"
sys.path.insert(0, str(scripts))
import pllm_score as score_a
import pllm_score_independent as score_b

revision = "4078f9eec"
outputs = score_b.ROOT


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def original(module, temporary):
    source = Path(module.__file__).resolve()
    tracked = subprocess.check_output(["git", "ls-files", "--full-name", str(source)], cwd=root, text=True).strip()
    path = temporary / source.name
    path.write_bytes(subprocess.check_output(["git", "show", f"{revision}:{tracked}"], cwd=root))
    spec = importlib.util.spec_from_file_location("original_" + source.stem, path)
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    return old


def scores(modules, rows, scenes):
    a, b = [m.score(rows, scenes)["T4"] for m in modules]
    assert abs(a["accuracy_pct"] - b["accuracy_pct"]) < 1e-9
    assert a["wer"].keys() == b["wer"].keys()
    for key, value in a["wer"].items():
        if value is None:
            assert b["wer"][key] is None
        else:
            assert abs(b["wer"][key] - value) < 1e-9
    return a


def measure(old):
    result = {}
    for split in ("test", "rsl"):
        manifest = outputs / "data" / f"specs-{split}.jsonl"
        scenes = {r["id"]: r for r in map(json.loads, manifest.read_bytes().splitlines())}
        archived = json.loads((outputs / "eval" / f"score-A-{split}.json").read_bytes())
        for cond in ("baseline", "sft"):
            path = outputs / "eval" / f"{cond}-{split}.jsonl"
            source = json.loads(path.with_name(path.stem + "-run.json").read_bytes())
            assert "SUBSTITUTE" in source["label"]
            rows = [r for r in map(json.loads, path.read_bytes().splitlines()) if r["task"] == "T4"]
            before = scores(old, rows, scenes)
            after = scores((score_a, score_b), rows, scenes)
            assert before == archived[cond]["T4"]
            assert before["n"] == after["n"] == len(rows) and before["wer"] == after["wer"]
            changes = []
            silent = []
            for row in rows:
                scene = scenes[row["id"]]
                if any(not s["dropped"] for s in scene["sources"]):
                    continue
                assert row["reference"] == "none" and scene["qa"][row["qa"]]["target_source"] is None
                silent.append(row)
                if score_a.C.norm_text(score_a.t4_hyp(row["prediction"])):
                    changes.append(row["id"])
            assert abs((before["accuracy_pct"] - after["accuracy_pct"]) * len(rows) / 100 - len(changes)) < 1e-8
            probe = silent[0]
            controlled = {}
            for prediction in ("none", "[a speaker is talking]"):
                example = [dict(probe, prediction=prediction)]
                controlled[prediction] = [scores(mods, example, scenes)["accuracy_pct"] for mods in (old, (score_a, score_b))]
            assert list(controlled.values()) == [[100., 100.], [100., 0.]]
            no_target = [r for r in rows if scenes[r["id"]]["qa"][r["qa"]]["target_source"] is None]
            result[f"{split}/{cond}"] = dict(examples=len(rows), silent=len(silent), wrong_transcript_ids=changes,
                before=before["accuracy_pct"], after=after["accuracy_pct"], wer_both=after["wer"],
                no_target_before=before["none_target_accuracy_pct"], no_target_after=after["none_target_accuracy_pct"],
                no_target_count=len(no_target), no_target_literal_none=sum(r["prediction"].strip()=="none" for r in no_target),
                fixed_input_control=dict(id=probe["id"], scores=controlled), manifest_sha256=sha(manifest),
                predictions_sha256=sha(path), model=source["label"])
    return result


if __name__ == "__main__":
    with TemporaryDirectory() as folder:
        old = tuple(original(m, Path(folder)) for m in (score_a, score_b))
        results = measure(old)
    path = here / "gemma-t4-silence-scores.json"
    pending = path.with_suffix(".pending")
    pending.write_text(json.dumps(dict(original_revision=revision,
        corrected_scorer_sha256=[sha(Path(m.__file__)) for m in (score_a, score_b)], results=results,
        official_gemma_cells=0), indent=1) + "\n")
    pending.replace(path)
