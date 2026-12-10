"""Check Table 1 with the NIST scorer or compare a fresh CPU replay with archived GPU runs."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nemo_table1 import BASE, HERE, annotations, measure, score  # noqa: E402
from nemo_inputs import CONDITIONS, expected_inputs, hash_file, resolve_audio  # noqa: E402


def software_stacks(cells):
    """Check both frozen 2.8 environments on every accessible condition, including the outlying cells."""
    rows = []
    for cell in cells:
        if not cell.get("measured"):
            continue
        ds, lat = cell["dataset"], cell["latency_s"]
        assert "cu13" in cell["measured"][0]["path"] and "cu12" in cell["measured"][1]["path"]
        code = CONDITIONS[ds]
        gold = expected_inputs(code)
        checks = []
        for prefix, env in [("nemo", "nemotron"), ("nemo-independent", "nemotron-independent")]:
            name = f"{prefix}-{code}-{lat}"
            if name == "nemo-sdm-30.4":
                name = "nemo-sdm-tiled"
            elif name == "nemo-independent-nsf-mhm-30.4":
                name += "-tiled"
            folder = BASE / ".artifacts/outputs" / name
            cmd = json.loads((folder / "command.json").read_bytes())
            envroot = (BASE / ".artifacts/env" / env).resolve()
            assert Path(cmd[0]).parent.parent.resolve() == envroot
            (version_file,) = envroot.glob("lib/python*/site-packages/torch/version.py")
            assert "__version__ = '2.8.0+cu128'" in version_file.read_text()
            assert {"precision=bf16", "batch_size=32", "ignore_overlap=false", "collar=0"}.issubset(cmd)
            parameters = dict(a.split("=", 1) for a in cmd[2:] if "=" in a)
            chunk, right, fifo, update = {
                "30.4": (340, 40, 40, 300),
                "1.04": (9, 4, 264, 222),
                "0.32": (3, 1, 264, 222),
            }[lat]
            assert [
                int(parameters[k])
                for k in ("chunk_len", "chunk_right_context", "fifo_len", "spkcache_update_period")
            ] == [chunk, right, fifo, update]
            assert int(parameters["spkcache_len"]) == 264 and Path(parameters["model_path"]).samefile(
                BASE / "models/nemotron/checkpoints/release/Nemotron-3-Diarization.nemo"
            )
            ordered = list(map(json.loads, (folder / "audio.jsonl").read_text().splitlines()))
            assert {Path(r["audio_filepath"]).stem for r in ordered} == gold.keys()
            for r in ordered:
                wave = Path(r["audio_filepath"])
                audio_sha, ref, frames = gold[wave.stem]
                assert hash_file(resolve_audio(wave)) == audio_sha and hash_file(
                    Path(r["rttm_filepath"]).resolve()
                ) == hash_file(ref.resolve())
                assert (
                    r["offset"] == 0
                    and abs(r["duration"] - frames / 16000) < 0.001
                    and not r.get("uem_filepath")
                )
            summary, _, _ = measure(folder, len(gold))
            assert (
                abs(summary["DER"] - json.loads((folder / "score.json").read_bytes())["DER_percent"])
                < 1e-5
            )
            summary.update(
                environment=env,
                command_sha256=hash_file(folder / "command.json"),
                torch_version_sha256=hash_file(version_file),
            )
            checks.append(summary)
        assert checks[0]["score_inputs_sha256"] == checks[1]["score_inputs_sha256"]
        values = [i["DER"] for i in checks + cell["measured"]]
        rows.append(
            dict(
                dataset=ds,
                latency_seconds=float(lat),
                paper_DER=cell["paper_DER"],
                torch_2_8_cu128=checks,
                torch_2_11_cu129=cell["measured"][1]["DER"],
                torch_2_12_cu132=cell["measured"][0]["DER"],
                max_abs_delta_pp=max(abs(v - cell["paper_DER"]) for v in values),
            )
        )
    assert len(rows) == 18
    return dict(
        conditions=rows,
        scope="The two PyTorch 2.8/CUDA 12.8 installations reproduce identical reference and hypothesis RTTM hashes in all conditions. Archive comparison of three software stacks; front-end memory/batching settings follow their recorded commands.",
        all_stacks_within_0_5pp=sum(r["max_abs_delta_pp"] <= 0.5 for r in rows),
        all_stacks_within_0_1pp=sum(r["max_abs_delta_pp"] <= 0.1 for r in rows),
        torch_2_8_within_0_1pp=sum(
            abs(r["torch_2_8_cu128"][0]["DER"] - r["paper_DER"]) <= 0.1 for r in rows
        ),
    )


def nist(folder, scorer):
    rows = [json.loads(line) for line in (folder / "audio.jsonl").read_text().splitlines()]
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        with (
            (root / "ref").open("wb") as ref,
            (root / "hyp").open("wb") as hyp,
            (root / "uem").open("w") as uem,
        ):
            for row in rows:
                uid = Path(row["audio_filepath"]).stem
                assert not row.get("uem_filepath") and row["offset"] == 0
                for path, output in [
                    (Path(row["rttm_filepath"]), ref),
                    (folder / "rttm" / (uid + ".rttm"), hyp),
                ]:
                    raw = path.read_bytes().strip()
                    assert all(
                        fields.split()[1:3] == [uid.encode(), b"1"] for fields in raw.splitlines()
                    )
                    output.write(raw + b"\n")
                uem.write(f"{uid} 1 0 {row['duration']:.8f}\n")
        output = subprocess.check_output(
            ["perl", scorer, "-r", "ref", "-s", "hyp", "-c", "0", "-u", "uem"],
            cwd=root,
            text=True,
            stderr=subprocess.PIPE,
        )

    def seconds(label):
        (value,) = re.findall(rf"^{label} =\s*([.\d]+) secs", output, re.M)
        return float(value)

    den = seconds("SCORED SPEAKER TIME")
    components = {
        k: seconds(label)
        for k, label in [
            ("miss", "MISSED SPEAKER TIME"),
            ("false_alarm", "FALARM SPEAKER TIME"),
            ("confusion", "SPEAKER ERROR TIME"),
        ]
    }
    return dict(
        recordings=len(rows),
        reference_seconds=den,
        error_seconds=components,
        DER=100 * sum(components.values()) / den,
    )


def check_nist(cells):
    scorer = (BASE / ".artifacts/src/diarizen/dscore/scorelib/md-eval-22.pl").resolve()
    checks = []
    for cell in cells:
        for run in cell.get("measured", []):
            m = nist(BASE / run["path"], scorer)
            assert m["recordings"] == run["recordings"]
            m.update(
                dataset=cell["dataset"],
                latency=cell["latency_s"],
                path=run["path"],
                difference_pp=m["DER"] - run["DER"],
            )
            checks.append(m)
            print(cell["dataset"], cell["latency_s"], m["difference_pp"], flush=True)
    assert len(checks) == 36
    return dict(
        scorer_sha256=hashlib.sha256(scorer.read_bytes()).hexdigest(),
        settings="zero collar, all overlap, each full recording",
        worst_difference_pp=max(abs(c["difference_pp"]) for c in checks),
        runs=checks,
    )


def compare_cpu(cells, path):
    replay = json.loads(path.read_bytes())
    latency = str(replay["latency_seconds"])
    (cell,) = [c for c in cells if c["dataset"] == replay["dataset"] and c["latency_s"] == latency]
    ids = set(replay["hypothesis_rttm"])
    assert ids == set(replay["inputs"])
    session = replay.get("session")
    whole_corpus = session is None
    assert len(ids) == (cell["measured"][0]["recordings"] if whole_corpus else 1)
    runs = list(cell["measured"])
    stacks = HERE / "nemotron-software-stacks.json"
    if stacks.is_file():
        (other,) = [
            r
            for r in json.loads(stacks.read_bytes())["conditions"]
            if r["dataset"] == replay["dataset"] and r["latency_seconds"] == float(latency)
        ]
        # The two independent 2.8 installations have identical RTTM files.
        runs.append(other["torch_2_8_cu128"][0])
    report = {}
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        for uid, content in replay["hypothesis_rttm"].items():
            (root / (uid + ".rttm")).write_text(content)
        for run in runs:
            folder = BASE / run["path"]
            summary, gpu, receipts = measure(folder, run["recordings"])
            assert summary["score_inputs_sha256"] == run["score_inputs_sha256"]
            rows = list(map(json.loads, (folder / "audio.jsonl").read_text().splitlines()))
            cpu_sums = {}
            for row in rows:
                uid = Path(row["audio_filepath"]).stem
                if uid not in ids:
                    continue
                ref_sha, start, end = receipts[uid]
                assert ref_sha == replay["inputs"][uid]["reference_sha256"]
                cpu_sums[uid] = score(
                    annotations(Path(row["rttm_filepath"]))[0],
                    annotations(root / (uid + ".rttm"))[0],
                    start,
                    end,
                )
                assert cpu_sums[uid][1] == gpu[uid][1]
            assert set(cpu_sums) == ids
            err = sum(v[0] for v in cpu_sums.values())
            den = sum(v[1] for v in cpu_sums.values())
            assert abs(100 * err / den - replay["scores"]["DER_percent"]) < 1e-5
            total = sum(v[1] for v in gpu.values())
            deltas = {uid: 100 * (cpu_sums[uid][0] - gpu[uid][0]) / total for uid in sorted(ids)}
            delta = sum(deltas.values())
            report[folder.name] = dict(
                full_DER=summary["DER"],
                same_recordings_DER=100 * sum(gpu[uid][0] for uid in ids) / den,
                change_full_DER_pp=delta,
                replacing_replayed_recordings_full_DER=summary["DER"] + delta,
                per_recording_contribution_pp=deltas,
            )
    return dict(
        dataset=replay["dataset"],
        session=session,
        latency_seconds=float(latency),
        replayed_recordings=len(ids),
        full_corpus=whole_corpus,
        CPU_DER=replay["scores"]["DER_percent"],
        replayed_speaker_seconds=den / 1e6,
        GPU_runs=report,
        scope="The contributions sum to the corpus DER change. Only IDs in the CPU replay are replaced.",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--software-stacks",
        action="store_true",
        help="verify the additional two archived PyTorch 2.8 runs per condition",
    )
    modes.add_argument(
        "--cpu-result",
        type=Path,
        help="Compare a completed Table 1 CPU replay against the verified GPU runs",
    )
    args = parser.parse_args()
    cells = json.loads((HERE / "nemotron-table1.json").read_bytes())
    if args.cpu_result:
        result = compare_cpu(cells, args.cpu_result)
        name = args.cpu_result.stem + "-comparison"
    elif args.software_stacks:
        result = software_stacks(cells)
        name = "nemotron-software-stacks"
    else:
        result = check_nist(cells)
        name = "nemotron-md-eval"
    dest = HERE / (name + ".json")
    pending = dest.with_suffix(".pending")
    pending.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    pending.replace(dest)
