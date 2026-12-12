"""Verify raw hypotheses, native log scores and the published targets before exporting the comparison."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import re

from nemo_inputs import BASE, CONDITIONS, hash_file
from nemo_revision_deps import PINNED, MAIN
from nemo_table1 import measure


def checked(run, max_batch_dur=3000):
    saved = json.loads((run / "score.json").read_bytes())
    cmd = json.loads((run / "command.json").read_bytes())
    assert f"max_batch_dur={max_batch_dur}" in cmd and "precision=bf16" in cmd
    rows = list(map(json.loads, (run / "audio.jsonl").read_bytes().splitlines()))
    score, _, _ = measure(BASE / run.relative_to(BASE), len(rows))
    for key, value in score.items():
        assert saved[key] == value, (run, key)
    log = (run / "inference.log").read_text()
    assert "Running inference on the dataset" in log
    native = re.findall(r"\| DER: (\d+\.\d+) \|", log)
    if not native or abs(100 * float(native[-1]) - score["DER"]) > 0.00501:
        raise ValueError(f"Native NeMo and independent DER disagree for {run}")
    return saved


def export(root, partial):
    paper = json.loads((BASE / "evidence/inputs/nemo-paper-table1.json").read_bytes())
    latencies = dict(
        paper["paper_targets"], **{"0.64": paper["additional_release_card_DER"]}
    )
    prior = json.loads(
        (BASE / "audit/priority-20261210/nemotron-table1.json").read_bytes()
    )
    prior_lookup = {
        (r["dataset"], r["latency_s"]): r["measured"][0]["DER"]
        for r in prior
        if r.get("measured")
    }
    entries = []
    session_differences = {}
    for dataset, code in dict(
        CONDITIONS, **{"DIHARD III": "dihard3", "CALLHOME-Part2": "callhome2"}
    ).items():
        for latency in ("30.4", "1.04", "0.64", "0.32"):
            target = latencies[latency][dataset]
            vals = []
            for revision in (PINNED, MAIN):
                run = root / revision[:7] / (code + "-" + latency)
                if (run / "score.json").is_file():
                    saved = checked(run)
                    assert saved["revision"] == revision and saved["condition"] == code
                    assert saved["paper_der"] == (None if latency == "0.64" else target)
                    vals.append(saved)
                else:
                    vals.append(None)
            a, b = vals
            if not a and code in CONDITIONS.values() and not partial:
                raise ValueError(f"Missing pinned full run: {dataset} {latency}")
            if not b and code in ("ali-near", "nsf-mhm", "sdm") and not partial:
                raise ValueError(f"Missing paired main run: {dataset} {latency}")
            if b:
                assert a and a["manifest_sha256"] == b["manifest_sha256"]
                assert a["checkpoint_sha256"] == b["checkpoint_sha256"]
                assert a["speaker_seconds"] == b["speaker_seconds"]
                pair = {}
                if a["score_inputs_sha256"] != b["score_inputs_sha256"]:
                    folder = root / PINNED[:7] / (code + "-" + latency) / "rttm"
                    main_hypotheses = root / MAIN[:7] / (code + "-" + latency) / "rttm"
                    for ref in folder.glob("*.rttm"):
                        before = ref.read_bytes()
                        after = (main_hypotheses / ref.name).read_bytes()
                        if before != after:
                            uid = ref.stem
                            old_lines, new_lines = (
                                before.decode().splitlines(),
                                after.decode().splitlines(),
                            )
                            pair[uid] = dict(
                                removed=list(
                                    (Counter(old_lines) - Counter(new_lines)).elements()
                                ),
                                added=list(
                                    (Counter(new_lines) - Counter(old_lines)).elements()
                                ),
                                error_delta_microseconds=(
                                    b["session_error_and_speaker_microseconds"][uid][0]
                                    - a["session_error_and_speaker_microseconds"][uid][
                                        0
                                    ]
                                ),
                            )
                session_differences[code + "-" + latency] = pair
            card = None
            if code in ("nsf-sc", "nsf-mhm"):
                folder = root / "card-batch" / PINNED[:7] / (code + "-" + latency)
                if (folder / "score.json").is_file():
                    card = checked(folder, 36000)
                    assert a and card["manifest_sha256"] == a["manifest_sha256"]
                    assert card["revision"] == PINNED
                    assert card["checkpoint_sha256"] == a["checkpoint_sha256"]
                    assert card["speaker_seconds"] == a["speaker_seconds"]
                elif not partial:
                    raise ValueError(
                        f"Missing model-card batch comparison: {dataset} {latency}"
                    )
            rowsize = {
                "dihard3": 259,
                "callhome2": 250,
                "sdm": 16,
                "ihm": 16,
                "ali-near": 20,
                "ali-far": 20,
                "nsf-sc": 160,
                "nsf-mhm": 160,
            }[code]
            if a:
                assert a["recordings"] == rowsize
            entries.append(
                dict(
                    dataset=dataset,
                    recordings=rowsize,
                    latency_s=latency,
                    target_source="model card" if latency == "0.64" else "Table 1",
                    target_DER=target,
                    previous_DER=prior_lookup.get((dataset, latency)),
                    pinned_DER=a["DER"] if a else None,
                    main_DER=b["DER"] if b else None,
                    pinned_card_batch_DER=card["DER"] if card else None,
                    card_batch_rttm_bytes_identical=(
                        a["score_inputs_sha256"] == card["score_inputs_sha256"]
                        if card
                        else None
                    ),
                    main_minus_pinned_pp=b["DER"] - a["DER"] if b else None,
                    paired_rttm_bytes_identical=(
                        a["score_inputs_sha256"] == b["score_inputs_sha256"]
                        if b
                        else None
                    ),
                    pinned_minus_target_pp=a["DER"] - target if a else None,
                    within_0_5pp=abs(a["DER"] - target) <= 0.5 if a else None,
                    audio=(
                        "SoX -R -m, locally selected headset tracks"
                        if code in ("ali-near", "nsf-mhm")
                        else "licensed audio incomplete"
                        if code in ("dihard3", "callhome2")
                        else "published input"
                    ),
                )
            )
    dest = root / "nemotron-conditions.csv"
    (root / "paired-session-differences.json").write_text(
        json.dumps(session_differences, indent=2, sort_keys=True) + "\n"
    )
    with dest.open("w") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(entries[0]))
        writer.writeheader()
        writer.writerows(entries)
    controls = []
    for code, limit in (("ali-near", 3000), ("nsf-mhm", 3000), ("nsf-mhm", 36000)):
        name = code + "-30.4"
        pcm = root / f"pcm24-{limit}" / PINNED[:7] / name
        sox = (root if limit == 3000 else root / "card-batch") / PINNED[:7] / name
        if not (pcm / "score.json").is_file() and partial:
            continue
        old, new = checked(pcm, limit), checked(sox, limit)
        assert old["revision"] == new["revision"] == PINNED
        assert old["checkpoint_sha256"] == new["checkpoint_sha256"]
        assert old["speaker_seconds"] == new["speaker_seconds"]

        def input_keys(folder):
            rows = map(json.loads, (folder / "audio.jsonl").read_bytes().splitlines())
            return [
                (
                    Path(r["audio_filepath"]).stem,
                    r["offset"],
                    r["duration"],
                    r["rttm_filepath"],
                )
                for r in rows
            ]

        assert input_keys(pcm) == input_keys(sox)
        controls.append(
            dict(
                condition=code,
                recordings=old["recordings"],
                latency_s=30.4,
                max_batch_dur_s=limit,
                previous_PCM24_DER=old["DER"],
                sox_PCM16_DER=new["DER"],
                sox_minus_previous_pp=new["DER"] - old["DER"],
            )
        )
    if controls:
        with (root / "headset-mix-comparison.csv").open("w") as fp:
            writer = csv.DictWriter(fp, fieldnames=list(controls[0]))
            writer.writeheader()
            writer.writerows(controls)
    repeats = {}
    for revision in (PINNED, MAIN):
        path = Path(revision[:7]) / "nsf-mhm-30.4"
        if not (root / "repeat" / path / "score.json").is_file() and partial:
            continue
        first, second = checked(root / path), checked(root / "repeat" / path)
        for key in (
            "manifest_sha256",
            "checkpoint_sha256",
            "revision",
            "recordings",
            "latency",
        ):
            assert first[key] == second[key], key
        assert first["runtime"][2:] == second["runtime"][2:]
        repeats[revision] = {
            "first_DER": first["DER"],
            "repeat_DER": second["DER"],
            "first_score_inputs_sha256": first["score_inputs_sha256"],
            "repeat_score_inputs_sha256": second["score_inputs_sha256"],
        }
    if repeats:
        (root / "nsf-repeat.json").write_text(json.dumps(repeats, indent=2) + "\n")
    sample = list(
        map(
            json.loads,
            (root / "licensed/dihard3/sample-only.jsonl").read_bytes().splitlines(),
        )
    )
    for run in (root / PINNED[:7]).glob("dihard-sample-*"):
        if (run / "score.json").exists():
            s = checked(run)
            (row,) = list(
                map(json.loads, (run / "audio.jsonl").read_bytes().splitlines())
            )
            assert s["recordings"] == len(sample) == 1
            for key in ("audio_filepath", "rttm_filepath"):
                assert hash_file(Path(row[key])) == hash_file(Path(sample[0][key]))
            assert (
                row["offset"] == sample[0]["offset"]
                and row["duration"] == sample[0]["duration"]
            )
    return entries


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--partial", action="store_true")
    args = p.parse_args()
    rows = export(args.root.resolve(), args.partial)
    print(
        "Pinned",
        sum(r["pinned_DER"] is not None for r in rows),
        "paired",
        sum(r["main_DER"] is not None for r in rows),
    )
