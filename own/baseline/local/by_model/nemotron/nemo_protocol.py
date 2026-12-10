"""Resolve paper Table 1 from source-controlled references and fixed, previously generated hypotheses."""

import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tarfile

import numpy as np
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nemo_table1 import BASE, HERE, annotations  # noqa: E402
from nemo_inputs import CONDITIONS  # noqa: E402

OUT = BASE / "audit/protocol-recovery-20261211"
FORCED = "9527b7c64846fb38316a610f32e9d3466bd6d8b7"
FAST = "e3d6c157d5e02c41ba409e3c032e467158b11100"


def sha(b):
    return hashlib.sha256(b).hexdigest()


def references():
    repo = BASE / ".artifacts/src/forced"
    folders = {}
    for code, d in [("ami", "AMI/test"), ("ali", "AliMeeting/Test_Ali_far")]:
        files = subprocess.check_output(
            ["git", "-C", repo, "ls-tree", "-r", "--name-only", FORCED, "--", d], text=True
        ).splitlines()
        folders[code] = {
            Path(f).stem: sha(subprocess.check_output(["git", "-C", repo, "show", FORCED + ":" + f]))
            for f in files
            if f.endswith(".rttm")
        }
        assert not any(f.endswith(".uem") for f in files)
    lock = json.loads((BASE / "locks/nsf-forced.json").read_bytes())
    archive = BASE / ".artifacts/docs/nsf-forced.tar.gz"
    assert FAST in lock["url"] and sha(archive.read_bytes()) == lock["sha256"]
    with tarfile.open(archive) as t:
        members = [m for m in t if m.isfile() and m.name.startswith("eval/")]
        assert not any(m.name.endswith(".uem") for m in members)
        folders["nsf"] = {
            Path(m.name).stem: sha(t.extractfile(m).read()) for m in members if m.name.endswith(".rttm")
        }
    assert list(map(len, folders.values())) == [16, 20, 160]
    return folders, lock


def regions(path, uid, n):
    rows, _ = annotations(path)
    labels = sorted({r[2] for r in rows})
    out = np.zeros((n, len(labels)), bool)
    for a, b, s in rows:
        out[int(np.ceil(a / 1e4 - 0.5)) : int(np.ceil(b / 1e4 - 0.5)), labels.index(s)] = True
    assert all(line.split()[1] == uid for line in path.read_text().splitlines())
    return out, labels


def meeting_divergence(paths):
    uid = "TS3003c"
    manifest = [json.loads(line) for line in (paths[0] / "audio.jsonl").read_text().splitlines()]
    row = next(r for r in manifest if Path(r["audio_filepath"]).stem == uid)
    n = round(row["duration"] * 100)
    ref, spk = regions(Path(row["rttm_filepath"]), uid, n)
    hyp = []
    maps = []
    for path in paths:
        h, labels = regions(path / "rttm" / (uid + ".rttm"), uid, n)
        a, b = linear_sum_assignment(ref.astype(float).T @ h, maximize=True)
        cols = np.zeros((n, ref.shape[1] + len(labels)), bool)
        cols[:, a] = h[:, b]
        extra = sorted(set(range(len(labels))) - set(b))
        cols[:, len(spk) : len(spk) + len(extra)] = h[:, extra]
        hyp.append(cols[:, : len(spk) + len(extra)])
        maps.append({labels[j].decode(): spk[i].decode() for i, j in zip(a, b)})
    w = max(x.shape[1] for x in hyp)
    x, y = (np.pad(h, ((0, 0), (0, w - h.shape[1]))) for h in hyp)
    different = (x != y).any(1)
    identity = different & (x.sum(1) == y.sum(1)) & (x.sum(1) > 0)

    def first(mask):
        edges = np.flatnonzero(np.diff(np.r_[False, mask, False].astype(int))).reshape(-1, 2)
        long = [(a, b) for a, b in edges if b - a >= 100]
        return dict(
            first_10ms=float(edges[0, 0] / 100) if len(edges) else None,
            first_continuous_second=[float(i / 100) for i in long[0]] if long else None,
            duration_s=float(mask.sum() / 100),
        )

    return dict(
        meeting=uid,
        comparison=[p.name for p in paths],
        speaker_maps=maps,
        any_activity_set_difference=first(different),
        same_cardinality_different_identity=first(identity),
        scope="RTTM evaluated on 10 ms frame centres using each run’s whole-recording optimal mapping to the reference. First sustained event means at least one uninterrupted second. Internal cache state is not observable from RTTM.",
    )


def main():
    gold, lock = references()
    prior = json.loads((HERE / "nemotron-table1.json").read_bytes())
    receipts = json.loads((HERE / "nemotron-inputs.json").read_bytes())
    rows = []
    protocol = {}
    for c in prior:
        ds = c["dataset"]
        lat = c["latency_s"]
        paper = c["paper_DER"]
        r = dict(
            dataset=ds,
            latency=lat,
            paper=paper,
            collar=0.25 if ds == "CALLHOME-Part2" else 0,
            include_overlap=True,
        )
        if "measured" not in c:
            r.update(
                status="BLOCKED / LICENSED AUDIO",
                measured=None,
                delta=None,
                numerical=None,
                verified=False,
            )
            rows.append(r)
            continue
        code = CONDITIONS[ds]
        src = "nsf" if code.startswith("nsf") else "ali" if code.startswith("ali") else "ami"
        values = []
        for run in c["measured"]:
            path = BASE / run["path"]
            raw = (path / "audio.jsonl").read_bytes()
            assert sha(raw) == run["manifest_sha256"]
            manifest = list(map(json.loads, raw.splitlines()))
            idx = {Path(t["audio_filepath"]).stem: t for t in manifest}
            assert idx.keys() == gold[src].keys() and len(idx) == len(manifest)
            cmd = json.loads((path / "command.json").read_bytes())
            args = dict(x.split("=", 1) for x in cmd if "=" in x)
            assert (
                float(args["collar"]) == 0
                and args["ignore_overlap"] == "false"
                and args["precision"] == "bf16"
            )
            fingerprint = {}
            for uid, t in idx.items():
                assert (
                    not t.get("uem_filepath")
                    and t["offset"] == 0
                    and t["duration"] > 0
                    and sha(Path(t["rttm_filepath"]).read_bytes()) == gold[src][uid]
                )
                fingerprint[uid] = [gold[src][uid], round(t["duration"] * 16000)]
            h = sha(json.dumps(fingerprint, sort_keys=True).encode())
            old = protocol.setdefault(
                code,
                dict(
                    IDs=sorted(idx),
                    trial_bytes_sha256=receipts[code]["trials_sha256"],
                    reference_region_sha256=h,
                    source=src,
                    sha256_by_recording=gold[src],
                ),
            )
            assert old["reference_region_sha256"] == h
            values.append(run["DER"])
        assert "cu13" in c["measured"][0]["path"]
        der = values[0]
        verified = code not in ("ali-near", "nsf-mhm")
        within = abs(der - paper) <= c["practical_tolerance_pp"]
        r.update(
            measured=der,
            delta=abs(der - paper),
            numerical=within,
            verified=verified,
            status=("PRACTICAL PASS" if verified else "NUMERICAL PASS / PROTOCOL UNVERIFIED")
            if within
            else "OUTSIDE TOLERANCE",
        )
        rows.append(r)
    ledger = list(csv.DictReader((BASE / "evidence/ledgers/PRACTICAL_REPRODUCTION_LEDGER.csv").open()))
    subset = [r for r in ledger if r["model"] == "nemotron"]
    checks = {
        k: sum(r[k] == v for r in ledger)
        for k, v in [("strict_status", "PASS"), ("practical_status", "PRACTICAL PASS")]
    }
    assert (
        len(ledger) == 126
        and checks["practical_status"] == 69
        and checks["strict_status"] == 35
        and len(subset) == 32
    )
    cells = [r for r in prior if r["dataset"] == "AMI Test SDM" and r["latency_s"] == "0.32"][0]
    paths = [BASE / r["path"] for r in cells["measured"]]
    data = dict(
        rows=rows,
        references=protocol,
        source_revisions=dict(NTT=FORCED, FastMSS=FAST, FastMSS_tar_sha256=lock["sha256"]),
        environment="Frozen current project default, NeMo 9b3fd80 / Torch 2.12.0+cu132, bf16 batch 32, card-default streaming parameters. Pre-existing deployment choice; paper does not publish exact runtime.",
        paper_practical=sum(x["status"] == "PRACTICAL PASS" for x in rows),
        ledger_practical=sum(r["practical_status"] == "PRACTICAL PASS" for r in subset),
        frozen_ledger=checks,
        ami_divergence=meeting_divergence(paths),
    )
    assert data["paper_practical"] == 12 and data["ledger_practical"] == 16
    (OUT / "nemotron-protocol.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
