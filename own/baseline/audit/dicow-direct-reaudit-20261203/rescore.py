"""CPU-only receipt verification and independent 5 s tcpWER re-score."""
import ast
import csv
from decimal import Decimal
import gzip
import hashlib
import importlib
from importlib.metadata import version
import io
import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile
import types

HERE = Path(__file__).resolve().parent
BASE = HERE.parent.parent
ART = (BASE / ".artifacts").resolve()
WORK = ART / "outputs/dicow-direct-20261203"
VALIDATION = HERE.parent / "dicow-direct-20261203/validation.json"
COMMIT = "4f100c039dd14e4a329afb9e5159eba70bd634aa"
BATCH_HASH = "764472f12148875558e037ea467aaabb6d2a5dacba7c4e6c9bbf1387ebf01142"
VALIDATION_HASH = "1098eb72eba119a2cea1d33ab07261ce4b5feb702bd2f88a0e0ac20cfd34c156"
CLEAN_HASH = "820fe4682d5729460e1cb0790eb7bd3a23aefa73828d890b623c2b345f2d1523"
COUNTS = ("errors", "length", "insertions", "deletions", "substitutions")
IDS = {
    ("libri3-both", "oracle"): "dicow-4e412db5c1554a88",
    ("libri3-both", "diar"): "dicow-c89526e8f05b76e2",
    ("nsf", "oracle"): "dicow-a2a6e52b97f9fa67",
    ("nsf", "diar"): "dicow-c345fc3ce0ad1d38",
    ("libri3-clean", "oracle"): "dicow-19881c06dc2cd0e7",
}


def require(value, message):
    if not value:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def publish(path, data):
    """Publish complete JSON without replacing an existing destination."""
    require(path.resolve().is_relative_to(HERE), f"outside audit directory: {path}")
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", delete=False) as tmp:
        try:
            json.dump(data, tmp, indent=2, allow_nan=False)
            tmp.write("\n")
            tmp.flush()
            os.fsync(tmp.fileno())
            os.link(tmp.name, path)
        finally:
            os.unlink(tmp.name)


def pinned():
    raw = VALIDATION.read_bytes()
    require(digest(raw) == VALIDATION_HASH, "preflight receipt hash")
    return json.loads(raw)


def tree(side):
    return ART / "src" / ("ts-asr-pristine-4f100c039dd1" + ("-b" if side == "b" else ""))


def decoder(side):
    return ART / "env" / ("dicow-official-torch270" + ("-b" if side == "b" else ""))


def scorer_env():
    import meeteval
    prefix = Path(sys.prefix).resolve()
    package = Path(meeteval.__file__).resolve()
    require(prefix == ART / "env/dicow-independent" and package.is_relative_to(prefix), "scorer prefix")
    packages = {}
    for side in "ab":
        official, = decoder(side).glob("lib/python*/site-packages/meeteval/__init__.py")
        require(not official.samefile(package), "shared producer/scorer meeteval installation")
        packages[side] = str(official)
    require(version("meeteval") == "0.4.2", "unexpected meeteval version")
    return dict(python=sys.version, executable=sys.executable, meeteval=version("meeteval"),
                module=str(package), producer_modules=packages, collar_seconds=5, script_sha256=sha(Path(__file__)))


def target(split, mode):
    cid = IDS[split, mode]
    data = (BASE / "master_evaluation.csv").read_bytes()
    row, = (r for r in csv.DictReader(io.StringIO(data.decode())) if r["condition_id"] == cid)
    require(row["metric"] == "tcpWER_percent" and row["commit"] == COMMIT, "paper metric or revision")
    return dict(condition_id=cid, published_percent=float(row["published_score"]),
                tolerance_pp=float(row["allowed_tolerance"]), checkpoint_sha256=json.loads(row["checkpoint_sha256"]),
                master_sha256=digest(data))


def tolerance(errors, length, paper):
    score = Decimal(errors) * 100 / Decimal(length)
    delta = abs(score - Decimal(str(paper["published_percent"])))
    return dict(tcpWER_percent=float(score), absolute_difference_pp=float(delta),
                within_tolerance=delta <= Decimal(str(paper["tolerance_pp"])))


def parts(cut):
    return cut["tracks"] if cut["type"] == "MixedCut" else [{"offset": cut["start"], "cut": cut}]


def session(cut):
    return cut["id"] if cut["type"] == "MixedCut" else cut["recording"]["id"]


def roster(ref, expected_sha, size):
    require(sha(ref) == expected_sha, f"manifest digest: {ref}")
    with gzip.open(ref, "rt") as f:
        cuts = list(map(json.loads, f))
    pairs = [(c["id"], session(c)) for c in cuts]
    require(len(cuts) == size and all(len(set(col)) == size for col in zip(*pairs)), "full manifest IDs")
    return cuts, digest(json.dumps(pairs).encode())


def normalizer():
    # Import only the release's text normalization, without initializing the decoder.
    pkg = types.ModuleType("audit_text_norm")
    pkg.__path__ = [str(tree("a") / "src/txt_norm")]
    sys.modules[pkg.__name__] = pkg
    return importlib.import_module("audit_text_norm.english").EnglishTextNormalizer()


def verify_reference(segments, cut, normalize):
    expected = []
    for track in parts(cut):
        for sup in track["cut"]["supervisions"]:
            start = track["offset"] + sup["start"]
            expected.append((sup["speaker"], normalize(sup["text"]), start, start + sup["duration"]))
    observed = [(s["speaker"], s["words"], float(s["start_time"]), float(s["end_time"])) for s in segments]
    require(len(expected) == len(observed), f"reference segment count: {session(cut)}")
    for x, y in zip(sorted(expected), sorted(observed)):
        require(x[:2] == y[:2] and all(abs(a-b) <= 1e-6 for a, b in zip(x[2:], y[2:])),
                f"manifest reference text/speaker/time: {session(cut)}")


class CoverageError(ValueError):
    pass


def table_rows(table, cuts):
    with table.open() as f:
        rows = list(csv.DictReader(f))
    expected = {session(c) for c in cuts}
    ids = {r["session_id"] for r in rows}
    dirs = {p.name for p in (table.parent / "wer").iterdir() if p.is_dir()}
    if len(rows) != len(expected) or ids != expected or dirs != expected:
        raise CoverageError(f"expected {len(expected)} sessions; CSV rows={len(rows)}, unique={len(ids)}, "
                            f"directories={len(dirs)}, missing IDs={len(expected-ids)}, extra IDs={len(ids-expected)}")
    return {r["session_id"]: r for r in rows}


def checked_counts(values, expected, where):
    for name in COUNTS:
        require(Decimal(str(values["tcp_" + name])) == expected[name], f"{where}: tcp_{name}")
    require(math.isclose(float(values["tcp_wer"]), expected["errors"] / expected["length"],
                         abs_tol=1e-12, rel_tol=0), f"{where}: tcp_wer")


def score(table, log, cuts, ref, paper):
    import meeteval
    rows = table_rows(table, cuts)
    norm = normalizer()
    totals = dict.fromkeys(COUNTS, 0)
    details = {}
    for cut in cuts:
        sid = session(cut)
        row = rows[sid]
        root = table.parent / "wer" / sid
        hyp_path = root / "tcp_wer_hyp.json"
        require(row["tcp_wer_hyp_json"] == str(hyp_path), f"{sid}: hypothesis path")
        ref_raw, hyp_raw = (root / "ref.json").read_bytes(), hyp_path.read_bytes()
        refs, hyps = [meeteval.io.SegLST.parse(raw.decode()) for raw in (ref_raw, hyp_raw)]
        require(len(refs) and all(s["session_id"] == sid for segs in (refs, hyps) for s in segs),
                f"{sid}: segment IDs")
        verify_reference(refs, cut, norm)
        if not len(hyps):
            hyps = meeteval.io.SegLST([dict(session_id=sid, speaker="", words="", start_time=0, end_time=0)])
        result = meeteval.wer.tcpwer(refs, hyps, collar=5)[sid]
        counts = {k: getattr(result, k) for k in COUNTS}
        checked_counts(row, counts, sid)
        for k in COUNTS:
            totals[k] += counts[k]
        details[sid] = dict(**counts, cut_id=cut["id"], ref_sha256=digest(ref_raw), hyp_sha256=digest(hyp_raw))
    with log.open(errors="replace") as f:
        metrics, = (ast.literal_eval(line[8:]) for line in f if line.startswith("Metrics {"))
    prefix = "test_" + ref.name.removesuffix(".jsonl.gz") + "_"
    checked_counts({k.removeprefix(prefix): v for k, v in metrics.items() if k.startswith(prefix)}, totals, str(log))
    return dict(sessions=len(cuts), counts=totals, **tolerance(totals["errors"], totals["length"], paper),
                paper=paper, table=str(table), table_sha256=sha(table), log=str(log), log_sha256=sha(log),
                per_session=details)


def decode_cmd(side, mode, ref, mask):
    cmd = [str(decoder(side) / "bin/python"), str(tree(side) / "src/main.py"),
           "+decode=dicow_v3_beam_joint" + ("_diar" if mode == "diar" else ""),
           f"model.whisper_model={ART}/models/dicow", *[f"data.{k}_cutsets=[{ref}]" for k in ("train","dev","eval")],
           "training.save_visualizations=false", "training.do_train=false", "training.decode_only=true"]
    if mode == "diar":
        cmd.extend(f"data.{k}_diar_cutsets=[{mask}]" for k in ("dev", "eval"))
    return cmd


def verify_driver(side, folder, ref, cuts, record):
    py = str(ART / "env" / ("diarizen-gpu" if side == "a" else "diarizen-independent") / "bin/python")
    rttms, mask = folder / "rttm", folder / ref.name
    commands = dict(driver=[py, str(tree(side) / "utils/diarizen_diar.py"), "--model=BUT-FIT/diarizen-wavlm-large-s80-md",
                            f"--input_cutset={ref}", f"--output_dir={rttms}"],
                    convert=[py, str(tree(side) / "utils/prepare_diar_cutset_from_rttm_dir.py"), f"--rttm_dir={rttms}",
                             f"--lhotse_manifest_path={ref}", f"--out_manifest_path={mask}"])
    require(json.loads((folder / "commands.json").read_bytes()) == commands, "driver commands")
    files = sorted(rttms.glob("*.rttm"))
    require({p.stem for p in files} == {session(c) for c in cuts}, "RTTM session roster")
    hashes = hashlib.sha256()
    for path in files:
        require(path.stat().st_size, f"empty {path}")
        hashes.update(f"{path.name}\t{sha(path)}\n".encode())
    with gzip.open(mask, "rt") as f:
        masks = list(map(json.loads, f))
    def pairs(items):
        return [(c["id"], session(c)) for c in items]
    require(pairs(masks) == pairs(cuts), "mask cut/session roster")
    sizes = [len({s["speaker"] for t in parts(c) for s in t["cut"]["supervisions"]}) for c in masks]
    require(min(sizes) > 0, "mask with no speakers")
    stats = dict(rttms=len(files), rttm_sha256=hashes.hexdigest(), mask_sha256=sha(mask), mask_items=sum(sizes))
    require(record["segments"] == stats, "receipt RTTM/mask hashes or counts")
    with (folder / "driver.log").open(errors="replace") as f:
        require(not any("Failed to process cut" in line for line in f), "driver skipped a cut")
    return dict(segments=stats, mask=str(mask), command=commands, command_sha256=sha(folder/"commands.json"))


def live(split, stage, side, folder, driver_audit=None):
    require(split in ("nsf", "libri3-both") and side in ("a", "b") and stage in ("oracle", "diar", "segments"),
            "unrecognized stage")
    require(folder == folder.resolve() and folder.parent == WORK/side/split
            and re.fullmatch(stage + r"-[1-9]\d*", folder.name), f"unexpected attempt: {folder}")
    cfg = pinned()
    inputs = cfg["inputs"][split]
    ref = Path(inputs["manifest"])
    cuts, ids_hash = roster(ref, inputs["manifest_sha256"], inputs["cuts"])
    require(ids_hash == inputs["ordered_cut_session_sha256"], "manifest roster hash")
    receipt = folder / "result.json"
    raw = receipt.read_bytes()
    rec = json.loads(raw)
    driver = stage == "segments"
    models = {k:v for k,v in cfg["models"].items() if k.startswith("BUT-FIT/DiCoW") != driver}
    identity = dict(split=split, installation=side, inputs=inputs, commit=COMMIT, tree=str(tree(side)),
                    tool_sha256=cfg["direct_sha256"], batch_sha256=BATCH_HASH, models=models)
    for k, value in identity.items():
        require(rec.get(k) == value, f"receipt {k}")
    if driver:
        outcome = verify_driver(side, folder, ref, cuts, rec)
    else:
        require(rec["mode"] == stage, "receipt mode")
        mask = None
        binding = {}
        if stage == "diar":
            require(driver_audit is not None, "missing verified driver audit")
            d = json.loads(driver_audit.read_bytes())
            require((d["split"], d["stage"], d["side"]) == (split, "segments", side), "driver identity")
            mask = Path(d["mask"])
            binding = dict(driver_receipt=d["receipt"], driver_receipt_sha256=d["receipt_sha256"], **d["segments"])
            require(all(rec.get(k) == v for k,v in binding.items()), "diar receipt driver binding")
            require(sha(Path(d["receipt"])) == d["receipt_sha256"] and sha(mask) == d["segments"]["mask_sha256"],
                    "driver receipt/mask changed")
        else:
            require(not any(k in rec for k in ("mask_sha256", "driver_receipt", "driver_receipt_sha256")), "oracle masks")
        cmdpath = folder / "command.json"
        cmd = json.loads(cmdpath.read_bytes())
        require(cmd == decode_cmd(side, stage, ref, mask), "decoder command or GT switches")
        table, = folder.rglob("all_session_wer.csv")
        log = folder / "decode.log"
        require(rec["table"] == str(table) and rec["table_sha256"] == sha(table)
                and rec["log_sha256"] == sha(log), "receipt table/log path or digest")
        outcome = score(table, log, cuts, ref, target(split, stage))
        verify_summary(rec, outcome)
        outcome.update(command=cmd, command_sha256=sha(cmdpath), **binding)
    require(sha(receipt) == digest(raw), "receipt changed during audit")
    return dict(split=split, stage=stage, side=side, receipt=str(receipt), receipt_sha256=digest(raw),
                identity=identity, scorer=scorer_env(), **outcome)


def verify_summary(rec, out):
    require(rec["sessions"] == out["sessions"] and rec["tcp_errors"] == out["counts"]["errors"]
            and rec["tcp_length"] == out["counts"]["length"], "receipt totals")
    require(math.isclose(rec["tcpWER_percent"], out["tcpWER_percent"], abs_tol=1e-10, rel_tol=0),
            "receipt tcpWER percent")


def controls(outdir):
    """Immutable, newly allocated output directory on each validation run."""
    require(outdir.parent.resolve() == HERE, "control output parent")
    outdir.mkdir(exist_ok=False)
    env = scorer_env()
    cfg = pinned()
    nsf = cfg["inputs"]["nsf"]
    cuts, _ = roster(Path(nsf["manifest"]), nsf["manifest_sha256"], nsf["cuts"])
    pilot = cfg["archived_nsf_pilot_reader"]
    table = Path(pilot["table"])
    require(sha(table) == pilot["table_sha256"], "pilot table hash")
    try:
        score(table, table.parents[5]/"decode.log", cuts, Path(nsf["manifest"]), target("nsf", "oracle"))
    except CoverageError as exc:
        negative = dict(status="rejected_incomplete", reason=str(exc), table=str(table),
                        table_sha256=sha(table), manifest_sha256=nsf["manifest_sha256"])
    else:
        raise RuntimeError("pilot accepted as a full condition")

    archived = BASE / "evidence/inputs/dicow-official-tree-condition-a-dicow-libri3-clean-oracle-ctc-native.json"
    raw = archived.read_bytes()
    require(digest(raw) == "04393f6a5cd26e4849d4e09c48a49f7626a2a4c3a93e16fd03478ed7bad7d94c", "archived receipt digest")
    rec = json.loads(raw)
    ref = Path(rec["manifest"])
    table = Path(rec["official_all_session_wer"])
    require(rec["full_condition"] and rec["returncode"] == 0 and rec["manifest_sha256"] == CLEAN_HASH
            and rec["official_commit"] == COMMIT and rec["official_command"] == decode_cmd("a", "oracle", ref, None)
            and sha(table) == rec["official_all_session_wer_sha256"], "archived receipt provenance")
    cuts, roster_hash = roster(ref, CLEAN_HASH, 3000)
    out = score(table, Path(rec["official_log"]), cuts, ref, target("libri3-clean", "oracle"))
    verify_summary(dict(rec, sessions=rec["condition_recordings"]), out)
    require(rec["sessions"] == {k:[v["errors"], v["length"]] for k,v in out["per_session"].items()},
            "archived session counts")
    prefix = "test_" + ref.name.removesuffix(".jsonl.gz") + "_"
    checked_counts({k.removeprefix(prefix): v for k,v in rec["official_metrics"].items()}, out["counts"], "archive")
    require(out["within_tolerance"], "comparable control outside tolerance")
    summary = {k:v for k,v in out.items() if k != "per_session"}
    publish(outdir/"clean-oracle-sessions.json", out["per_session"])
    publish(outdir/"validation.json", dict(scorer=env, completed=dict(status="verified", **summary,
            receipt=str(archived), receipt_sha256=digest(raw), manifest=str(ref), manifest_sha256=CLEAN_HASH,
            ordered_cut_session_sha256=roster_hash, official_command=rec["official_command"]),
            incomplete=negative))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--controls", type=Path)
    group.add_argument("--stage", nargs=3, metavar=("SPLIT","STAGE","SIDE"))
    parser.add_argument("--attempt", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--driver-audit", type=Path)
    args = parser.parse_args()
    if args.controls:
        controls(args.controls.resolve())
    else:
        scorer_env()
        publish(args.out, live(*args.stage, args.attempt, args.driver_audit))
