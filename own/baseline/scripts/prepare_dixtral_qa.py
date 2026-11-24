"""Prepare the original evaluation cutset for Dixtral_QA from the two pinned releases."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import requests

from evaluation.io import digest

NSF = "microsoft/NOTSOFAR"
QAREPO = "popcornell/NSF-QA"
NSF_REV = "ba8fd0f034ce185fe4d24f47e53b4b8194795f07"
QA_REV = "3118bfb7f5e731a4a0131dc4a5db0b5814d19399"
VERSION = "240629.1_eval_small_with_GT"
PREFIX = f"benchmark-datasets/eval_set/{VERSION}"


def identity(file, item):
    if not file.is_file() or file.stat().st_size != item["size"]:
        return False
    if item.get("lfs"):
        return digest(file) == item["lfs"]["oid"]
    h = hashlib.sha1(f"blob {item['size']}\0".encode())
    with file.open("rb") as stream:
        for b in iter(lambda: stream.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest() == item["oid"]


def tree(repo, revision, folder):
    url = f"https://huggingface.co/api/datasets/{repo}/tree/{revision}/{folder}"
    response = requests.get(url, params=dict(recursive="true", limit=1000), timeout=45)
    rows = []
    while True:
        response.raise_for_status()
        rows.extend(r for r in response.json() if r["type"] == "file")
        if "next" not in response.links:
            return rows
        response = requests.get(response.links["next"]["url"], timeout=45)


def obtain(item, repo, rev, root, mirror=None):
    path = root / item["path"]
    if identity(path, item):
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    if mirror and identity(mirror, item):
        path.symlink_to(mirror.resolve())
        return path
    url = f"https://huggingface.co/datasets/{repo}/resolve/{rev}/{item['path']}"
    with tempfile.NamedTemporaryFile(dir=path.parent) as tmp:
        with requests.get(url, stream=True, timeout=60) as response:
            response.raise_for_status()
            for block in response.iter_content(1 << 20):
                tmp.write(block)
        tmp.flush()
        if not identity(Path(tmp.name), item):
            raise ValueError(f"Published object mismatch {path}")
        # Move only a verified, closed copy into the persistent cache.
        staged = Path(tmp.name + ".checked")
        shutil.copyfile(tmp.name, staged)
        staged.replace(path)
    return path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("cache", "release_root", "output", "receipt"):
        p.add_argument(k, type=Path)
    p.add_argument(
        "--full-version",
        default="240825.1_eval_full_with_GT",
        help="Optional existing full release under release_root/benchmark-datasets/eval_set",
    )
    args = p.parse_args()
    prefix = Path(PREFIX)
    rows = tree(NSF, NSF_REV, PREFIX)
    sources = [
        r
        for r in rows
        if Path(r["path"]).name == "gt_transcription.json"
        or ("/sc_" in r["path"] and r["path"].endswith("/ch0.wav"))
    ]
    questions = tree(QAREPO, QA_REV, "qa_annotations")
    annotations = [
        r
        for r in questions
        if r["path"] == "qa_annotations/eval_qa_flat.json"
        or (
            r["path"].startswith("qa_annotations/summaries/eval/")
            and r["path"].endswith("_summaries.json")
        )
    ]
    if len(sources) != 240 or len(annotations) != 81:
        raise ValueError("Unexpected published eval release inventory")
    source_root = args.cache.resolve() / "nsf"
    qa_root = args.cache.resolve() / "qa"

    def acquire(row):
        orig = Path(row["path"])
        full = (
            args.release_root
            / "benchmark-datasets/eval_set"
            / args.full_version
            / orig.relative_to(prefix)
        )
        return obtain(row, NSF, NSF_REV, source_root, full)

    with ThreadPoolExecutor(6) as pool:
        for _ in pool.map(acquire, sources):
            pass
        for _ in pool.map(lambda r: obtain(r, QAREPO, QA_REV, qa_root), annotations):
            pass
    rec = qa_root / "qa_annotations"
    flat = json.loads((rec / "eval_qa_flat.json").read_text())
    expected = Counter((r["session_id"], r["speaker"]) for r in flat)
    sidset = {key[0] for key in expected}
    if len(flat) != 7861 or len(sidset) != 80:
        raise ValueError("Incomplete QA evaluation set")
    args.output.mkdir(parents=True, exist_ok=False)
    from lhotse.recipes.notsofar1 import prepare_notsofar1
    from lhotse import CutSet
    import lhotse

    prepare_notsofar1(source_root, args.output)
    tag = args.output / f"notsofar1_sdm_eval_set_{VERSION}"

    def file(suffix):
        return str(tag) + suffix

    prep = Path("vendor/mt_asr_data_prep/src")
    subprocess.run(
        [
            sys.executable,
            str(prep / "create_cutset.py"),
            "--input_recset",
            file("_recordings.jsonl.gz"),
            "--input_supset",
            file("_supervisions.jsonl.gz"),
            "--output",
            file("_unprefixed.jsonl.gz"),
        ],
        check=True,
    )
    subprocess.run(
        [
            sys.executable,
            str(prep / "add_prefix.py"),
            "--input_manifest",
            file("_unprefixed.jsonl.gz"),
            "--output_manifest",
            file("_cutset.jsonl.gz"),
            "--prefix",
            "sdm",
        ],
        check=True,
    )
    cmd = [
        sys.executable,
        "vendor/dixtral/utils/populate_cutset.py",
        "--cutset_path",
        file("_cutset.jsonl.gz"),
        "--qa_dir",
        str(rec),
        "--summary_dir",
        str(rec / "summaries"),
        "--split",
        "eval",
        "--output_cutset",
        file("_cutset_qa.jsonl.gz"),
    ]
    subprocess.run(cmd, check=True)
    cuts = CutSet.from_file(file("_cutset_qa.jsonl.gz"))
    totals = Counter()
    per = Counter()
    for cut in cuts:
        sid = cut.recording_id.removeprefix("sdm_").split("_sc")[0]
        per[sid] += 1
        for speaker, items in cut.custom["speakers"].items():
            qa = [q for q in items if q["qa_category"] != "summary"]
            if len(qa) != expected[(sid, speaker)]:
                raise ValueError(f"Changed evaluation questions in {sid}/{speaker}")
            totals["qa"] += len(qa)
            totals["summary"] += sum(q["qa_category"] == "summary" for q in items)
    if per.keys() != sidset or set(per.values()) != {2}:
        raise ValueError("Expected two official devices for each meeting")
    result = dict(
        lhotse=lhotse.__version__,
        nsf_revision=NSF_REV,
        qa_revision=QA_REV,
        input_objects=len(sources),
        verified_full_release_objects=sum(
            1 for r in sources if (source_root / r["path"]).is_symlink()
        ),
        official_single_channel_devices=len(cuts),
        meetings=len(per),
        flat_questions=len(flat),
        unique_meeting_speakers=len(expected),
        question_types=dict(Counter(r["type"] for r in flat)),
        populated_tasks=totals,
        flat_questions_times_devices=len(flat) * 2,
        question_slots_unmatched=len(flat) * 2 - totals["qa"],
        cutset_sha256=digest(file("_cutset_qa.jsonl.gz")),
        qa_annotation_sha256=digest(rec / "eval_qa_flat.json"),
        conditioning="author native SDM cutset with ground-truth speaker activities",
        scope="input and task construction only; no model or Gemini judge score",
    )
    with args.receipt.open("x") as stream:
        json.dump(result, stream, indent=2)


if __name__ == "__main__":
    main()
