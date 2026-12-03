"""Shared-input DiariZen v2 AISHELL-4 follow-up. Run register before starting the service."""
import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
ART = (BASE / ".artifacts").resolve()
OUT = HERE / "full-meeting"
REG = OUT / "preregistration.json"
CANON = ART / "outputs/diarizen-v2-aishell4-soxr"
SRC = ART / "src/diarizen"
DATA = SRC / "recipes/diar_ssl/data/AMI_AliMeeting_AISHELL4/test/AISHELL4"
SCORE = SRC / "dscore/score.py"
FOCUS = "L_R004S02C01"
ENVS = {"release": "diarizen-official-torch211", "comparison": "diarizen-gpu"}
WORKER = HERE / "full_infer.py"
GIB = 1024 ** 3


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def save(path, value):
    tmp = path.with_suffix(path.suffix + ".pending")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def check(ok, message):
    if not ok:
        raise ValueError(message)


def capacity():
    mem = Path("/proc/meminfo").read_text()
    amount = lambda key: int(re.search(r"^" + key + r":\s+(\d+)", mem, re.M)[1]) * 1024
    return dict(mem_available=amount("MemAvailable"), mem_total=amount("MemTotal"),
                swap_free=amount("SwapFree"), load=os.getloadavg(), cpus=sorted(os.sched_getaffinity(0)),
                disk_free=shutil.disk_usage(HERE).free)


def register():
    check(not REG.exists(), "preregistration exists")
    OUT.mkdir(exist_ok=True)
    frozen = load(BASE / "research_baseline/BASELINES_FROZEN.json")
    restore = BASE / "evidence/inputs/restore-repeatable-mono-20261128.json"
    check(sha(restore) == frozen["verification"]["restored_inputs"][str(restore.relative_to(BASE))], "restore proof")
    prep = [json.loads(line) for line in (CANON / "preprocessing.jsonl").read_text().splitlines()]
    ids = [line.split()[0] for line in (DATA / "wav.scp").read_text().splitlines()]
    check(len(ids) == len(set(ids)) == 20 and ids == [r["uri"] for r in prep], "AISHELL roster")
    recordings = load(CANON / "recordings.json")
    check(ids == [r["uri"] for r in recordings], "canonical result roster")
    pilot = load(HERE / "diag.ktRWQqhJ/receipt.json")
    check(pilot["recording"] == FOCUS, "prior selection")
    ref_lines = (DATA / "rttm").read_bytes().splitlines(keepends=True)
    rows = []
    for item, original in zip(prep, recordings):
        uid = item["uri"]
        flac = CANON / (uid + ".flac")
        digest = sha(flac)
        check(digest == item["lossless_sha256"] == original["input_sha256"], uid)
        if uid == FOCUS:
            check(digest == pilot["runs"][0]["flac_sha256"], "prior window source")
        mu = json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-show_streams", "-of", "json", flac]))["streams"]
        stream, = mu
        check((stream["codec_name"], stream["channels"], stream["time_base"], stream["bits_per_raw_sample"])
              == ("flac", 1, "1/16000", "16"), uid)
        pcm = subprocess.check_output(["ffmpeg", "-nostdin", "-v", "error", "-i", flac, "-map", "0:a:0",
                                       "-c:a", "pcm_f32le", "-f", "hash", "-hash", "sha256", "-"], text=True)
        ref = b"".join(line for line in ref_lines if line.split()[1].decode() == uid)
        check(ref, uid + " reference")
        rows.append(dict(uri=uid, path=str(flac), flac_sha256=digest, frames=stream["duration_ts"],
                         pcm_float32_sha256=pcm.strip().split("=")[1], source_sha256=item["source_sha256"],
                         reference_sha256=hashlib.sha256(ref).hexdigest()))
    input_files = [DATA / "rttm", DATA / "wav.scp", CANON / "preprocessing.jsonl", CANON / "recordings.json",
                   restore, HERE / "diag.ktRWQqhJ/receipt.json", SCORE, *sorted((SCORE.parent / "scorelib").glob("*.py")),
                   SCORE.parent / "scorelib/md-eval-22.pl", BASE / "tools/diarizen_aishell_error_components.py",
                   Path(__file__), WORKER, HERE / "launch-full.sh"]
    checkpoint = {"diarizen-v2/config.toml": pilot["runs"][0]["config_hash"], **pilot["runs"][0]["model_hashes"]}
    for name, expected in checkpoint.items():
        check(sha(ART / "models" / name) == expected, name)
    source_files = [SRC / "diarizen/pipelines/inference.py", SRC / "diarizen/models/eend/model_wavlm_conformer.py",
                    *[SRC / "pyannote-audio/pyannote/audio" / f for f in
                      ("core/inference.py", "pipelines/speaker_diarization.py", "pipelines/clustering.py")]]
    locked = load(BASE / "locks/hub.json")
    reg = dict(preregistered_utc=now(), experiment="AISHELL-4 test, whole-meeting, shared repeatable SoX -R render",
               selected=FOCUS, native_roster=ids, run_order=[FOCUS, *[x for x in ids if x != FOCUS]], rows=rows,
               estimand="Paired environment difference on identical full-meeting PCM. Fit VBx independently per meeting and environment.",
               environments=ENVS, torch={"release":"2.1.1+cpu", "comparison":"2.8.0+cu128"},
               device="cpu", seed=1234, threads=4, interop=1, blas=1, batch_size=32,
               config="Read unmodified config.toml. No thresholds, collars or speaker counts fitted to test data.",
               scoring="Repository dscore, 0 collar, overlap included, default generated UEM, 15 digits. Same scorer interpreter for both.",
               endpoints=["powerset scores", "hard activity", "median-filtered activity", "embeddings", "raw and active VBx assignments",
                          "cluster scores and centroids", "speaker count", "discrete diarization", "RTTM", "per-meeting and pooled DER components"],
               continuation="Both selected-meeting scores before proceeding. One worker at a time. Continue irrespective of DER or agreement.",
               capacity_at_registration=capacity(), checkpoint_sha256=checkpoint,
               revisions={k:locked[k]["revision"] for k in ("diarizen-v2","embedding")},
               canonical_source_sha256={str(p.relative_to(SRC)):sha(p) for p in source_files},
               file_sha256={str(p.resolve()):sha(p) for p in input_files})
    save(REG, reg)
    print("Preregistered", len(rows), "recordings", sha(REG), flush=True)


def python(side):
    return str(ART / "env" / ENVS[side] / "bin/python")


def score(folder, uid, refs, hyps):
    env_python = python("comparison")
    cmd = [env_python, "-B", str(SCORE), "-r", str(refs), "-s", *map(str, hyps), "--collar", "0", "--n_digits", "15"]
    result = subprocess.run(cmd, capture_output=True, text=True, check=True)
    (folder / "dscore.txt").write_text(result.stdout)
    (folder / "dscore.stderr").write_text(result.stderr)
    line, = [x for x in result.stdout.splitlines() if x.startswith("*** OVERALL ***")]
    der = float(line.split()[3])
    raw = folder / "md-eval.txt"
    program = ("import sys,json; from pathlib import Path; sys.path.insert(0,sys.argv[1]); "
               "from diarizen_aishell_error_components import components; "
               "print(json.dumps(components(Path(sys.argv[2]),list(map(Path,sys.argv[4:])),Path(sys.argv[3]))))")
    components = json.loads(subprocess.check_output([env_python, "-IB", "-c", program, str(BASE/"tools"),
                                                     str(refs), str(raw), *map(str,hyps)]))
    counts = components["ALL"]
    check(abs(100 * sum(counts[k] for k in ("miss","false_alarm","confusion")) / counts["reference"] - der) < 1e-8,
          "dscore and md-eval disagree")
    return dict(uri=uid, DER_percent=der, components_us=counts, command=cmd, dscore_sha256=sha(folder/"dscore.txt"),
                md_eval_sha256=sha(raw), reference_sha256=sha(refs))


def wait_for_capacity():
    while True:
        c = capacity()
        if c["mem_available"] >= 24 * GIB and c["disk_free"] >= 12 * GIB:
            return
        print(now(), "waiting for capacity", c, flush=True)
        time.sleep(60)


def report(reg):
    results = {}
    for uid in reg["run_order"]:
        sides = {}
        for side in ENVS:
            path = OUT / uid / side / "score.json"
            if path.exists():
                sides[side] = load(path)
        if sides:
            results[uid] = sides
    lines = ["recording\trelease_DER_percent\tcomparison_DER_percent\tcomparison_minus_release_pp\tRTTM_equal"]
    for uid, sides in results.items():
        a, b = (sides.get(side, {}) for side in ENVS)
        delta = b["DER_percent"] - a["DER_percent"] if a and b else ""
        same = a["rttm_sha256"] == b["rttm_sha256"] if a and b else ""
        lines.append("\t".join(map(str, (uid, a.get("DER_percent",""), b.get("DER_percent",""), delta, same))))
    tmp = OUT / "per-record.tsv.pending"
    tmp.write_text("\n".join(lines)+"\n")
    tmp.replace(OUT / "per-record.tsv")


def run():
    reg = load(REG)
    for p, digest in reg["file_sha256"].items():
        check(sha(p) == digest, "registered file changed: " + p)
    for name, digest in reg["checkpoint_sha256"].items():
        check(sha(ART / "models" / name) == digest, name)
    rows = {r["uri"]: r for r in reg["rows"]}
    ref_lines = (DATA / "rttm").read_bytes().splitlines(keepends=True)
    report(reg)
    for uid in reg["run_order"]:
        row = rows[uid]
        check(sha(row["path"]) == row["flac_sha256"], uid)
        folder = OUT / uid
        folder.mkdir(exist_ok=True)
        ref = folder / "reference.rttm"
        if not ref.exists():
            ref.write_bytes(b"".join(line for line in ref_lines if line.split()[1].decode() == uid))
        check(sha(ref) == row["reference_sha256"], uid + " reference")
        for side in ENVS:
            dest = folder / side
            dest.mkdir(exist_ok=True)
            done = dest / "inference.json"
            if not done.exists():
                wait_for_capacity()
                attempt = dest / ("attempt-" + str(time.time_ns()))
                attempt.mkdir()
                print(now(), uid, side, attempt.name, flush=True)
                with (attempt / "native.log").open("w") as log:
                    subprocess.run([python(side), "-IBu", WORKER, REG, uid, side, attempt], check=True,
                                   stdout=log, stderr=subprocess.STDOUT)
                result = load(attempt / "receipt.json")
                save(done, dict(attempt=attempt.name, receipt_sha256=sha(attempt/"receipt.json")))
            completed = load(done)
            attempt = dest / completed["attempt"]
            check(sha(attempt/"receipt.json") == completed["receipt_sha256"], "receipt digest")
            result = load(attempt/"receipt.json")
            hyp = attempt / "hyp.rttm"
            check(result["reg_sha256"] == sha(REG) and result["rttm_sha256"] == sha(hyp), "inference identity")
            scored = dest / "score.json"
            if not scored.exists():
                stats = score(dest, uid, ref, [hyp])
                save(scored, dict(**stats, rttm_sha256=sha(hyp), inference_receipt_sha256=completed["receipt_sha256"]))
                print(now(), uid, side, "DER", stats["DER_percent"], flush=True)
            else:
                check(load(scored)["inference_receipt_sha256"] == completed["receipt_sha256"] and
                      load(scored)["dscore_sha256"] == sha(dest/"dscore.txt"), "cached score")
            report(reg)
        pair = folder/"stages.json"
        if not pair.exists():
            subprocess.run([python("comparison"), "-IB", WORKER, "compare", folder], check=True)
    pooled = {}
    for side in ENVS:
        dest = OUT / ("pooled-" + side)
        dest.mkdir(exist_ok=True)
        hyps = [OUT / uid / side / load(OUT/uid/side/"inference.json")["attempt"] / "hyp.rttm" for uid in reg["native_roster"]]
        pooled[side] = score(dest, "ALL", DATA/"rttm", hyps)
        for key, value in pooled[side]["components_us"].items():
            check(value == sum(load(OUT/u/side/"score.json")["components_us"][key] for u in reg["native_roster"]), key)
    save(OUT/"complete.json", dict(finished_utc=now(), reg_sha256=sha(REG), recordings=len(rows), pooled=pooled))


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    with (OUT/"job.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if sys.argv[1:] == ["register"]:
            register()
        elif sys.argv[1:] == ["run"]:
            run()
        else:
            sys.exit("use register or run")
