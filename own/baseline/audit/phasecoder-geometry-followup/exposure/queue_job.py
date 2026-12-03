"""Park on the full DiCoW P0 receipt, then run bounded checkpointed leases."""

from contextlib import ExitStack, contextmanager
import csv
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plan import ART, BASE, HERE, HISTORY, OUT, LOCKS, CHUNK, folder, read, write, sha, next_chunk

DICOW = ART / "outputs/dicow-direct-20261203"
P0_UNIT = "dicow-direct-20261203.service"
BOUND = "batch-nsh5zmsc"
EXPECTED = {
    f"{split}/{stage}/{side}"
    for split in ("libri3-both", "nsf")
    for stage in ("segments", "oracle", "diar")
    for side in "ab"
}
LIMIT = 150 * 60
FIELDS = "index,name,memory.total,memory.used,memory.free,utilization.gpu,temperature.gpu,power.draw"


def now():
    return datetime.now(timezone.utc).isoformat()


def p0_receipt(unit, root, bound):
    if unit != "inactive":
        return None
    floor = (root / bound / "plan.json").stat().st_mtime_ns
    candidates = [p for p in root.glob("batch-*/plan.json") if p.stat().st_mtime_ns >= floor]
    latest = max(candidates, key=lambda p: p.stat().st_mtime_ns).with_name("summary.json")
    if latest.exists():
        statuses = read(latest)["statuses"]
        if set(statuses) == EXPECTED and set(statuses.values()) <= {"reused", "completed"}:
            return str(latest)
    return None


def admission():
    state = subprocess.check_output(
        ["systemctl", "--user", "show", P0_UNIT, "-p", "ActiveState", "--value"], text=True, timeout=10
    ).strip()
    return p0_receipt(state, DICOW, BOUND)


@contextmanager
def leases(root):
    with ExitStack() as stack:
        handles = []
        for name in LOCKS:
            f = stack.enter_context((root / name).open("rb"))
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                yield None
                return
            handles.append(f.fileno())
        yield handles


def assert_leases():
    fds = list(map(int, os.environ["EXPOSURE_LEASES"].split(",")))
    assert len(fds) == 2
    for name, fd in zip(LOCKS, fds):
        path = ART / name
        assert os.path.samestat(os.fstat(fd), path.stat())
        # This succeeds on the inherited open file description already owned by the supervisor.
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    return fds


def gpu(kind, fields):
    raw = subprocess.check_output(
        ["nvidia-smi", f"--query-{kind}={fields}", "--format=csv,noheader,nounits"], text=True, timeout=5
    )
    return list(csv.reader(raw.strip().splitlines(), skipinitialspace=True))


def available_kib():
    return int(
        next(
            s.split()[1]
            for s in Path("/proc/meminfo").read_text().splitlines()
            if s.startswith("MemAvailable:")
        )
    )


def hold(k, end, attempt):
    fds = assert_leases()
    if not admission():
        return 75
    disk = subprocess.run(
        [
            sys.executable,
            "-IB",
            str(BASE / "tools/training_disk_preflight.py"),
            str(OUT),
            "--data",
            "0",
            "--checkpoints",
            "800000000",
            "--temporary",
            "200000000",
            "--reserve",
            "42000000000",
            "--capture-seconds",
            "1200",
        ],
        capture_output=True,
        text=True,
        timeout=10,
    )
    board, apps = gpu("gpu", FIELDS), gpu("compute-apps", "pid,used_gpu_memory")
    mem = available_kib()
    write(
        attempt / "preflight.json",
        dict(
            at=now(),
            disk=json.loads(disk.stdout),
            gpu_fields=FIELDS,
            gpu=board,
            apps=apps,
            host_available_kib=mem,
        ),
    )
    if disk.returncode or apps or len(board) != 1 or int(board[0][4]) < 4000 or mem < 11 * 1024**2:
        return 75
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES="0",
        JAX_PLATFORMS="cuda",
        XLA_PYTHON_CLIENT_MEM_FRACTION="0.16",
        XLA_FLAGS="--xla_gpu_enable_triton_gemm=false --xla_gpu_autotune_level=0",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
    )
    with (attempt / "worker.log").open("x") as log, (attempt / "telemetry.csv").open("x", newline="") as tf:
        writer = csv.writer(tf)
        writer.writerow(
            [
                "utc",
                "elapsed_seconds",
                "used_mib",
                "free_mib",
                "util_pct",
                "temperature_c",
                "power_w",
                "process_used_mib",
                "worker_rss_kib",
                "worker_peak_rss_kib",
                "host_available_kib",
                "disk_free_bytes",
            ]
        )
        clock = time.monotonic()
        cmd = [str(ART / "env/phasecoder-gpu/bin/python"), "-IB", str(HERE / "train.py"), str(k), str(end)]
        proc = subprocess.Popen(cmd, env=env, pass_fds=fds, stdout=log, stderr=subprocess.STDOUT, cwd=BASE)
        try:
            while proc.poll() is None:
                card = gpu("gpu", FIELDS)[0]
                jobs = dict(gpu("compute-apps", "pid,used_gpu_memory"))
                try:
                    status = Path("/proc", str(proc.pid), "status").read_text().splitlines()
                except FileNotFoundError:
                    status = []
                rss = {s.split(":")[0]: s.split()[1] for s in status if s.startswith(("VmRSS:", "VmHWM:"))}
                writer.writerow(
                    [
                        now(),
                        round(time.monotonic() - clock, 2),
                        *card[3:],
                        jobs.get(str(proc.pid), ""),
                        rss.get("VmRSS", ""),
                        rss.get("VmHWM", ""),
                        available_kib(),
                        shutil.disk_usage(OUT).free,
                    ]
                )
                tf.flush()
                try:
                    proc.wait(timeout=4)
                except subprocess.TimeoutExpired:
                    pass
        finally:
            if proc.poll() is None:
                proc.kill()
            proc.wait()
    if proc.returncode != 0 or not folder(k, end).joinpath("result.json").is_file():
        raise RuntimeError(f"Training failed in {attempt}")
    return 0


def validate():
    for path, digest in read(HERE / "registration.json")["sha256"].items():
        if sha(BASE / path) != digest:
            raise RuntimeError(f"Registration hash mismatch: {path}")


def status(phase, **kw):
    doc = dict(phase=phase, **kw)
    p = OUT / "status.json"
    if p.exists() and {k: v for k, v in read(p).items() if k != "utc"} == doc:
        return
    write(p, dict(doc, utc=now()))


def charged():
    total = 0.0
    for p in (OUT / "leases").glob("*/claim.json"):
        result = p.with_name("release.json")
        if not result.exists():
            raise RuntimeError(f"Interrupted lease, automatic repetition disabled: {p}")
        r = read(result)
        if r["code"] not in (0, 75):
            raise RuntimeError(f"Prior attempt stopped: {result}")
        total += r["seconds"]
    return total


def summary(outcome, total):
    results = {}
    for k in (8, 16):
        p = folder(k, CHUNK * k) / "result.json"
        if p.exists():
            d = read(p)
            results[k] = {
                key: d[key] for key in ("step", "metrics", "paired_hits", "params_sha256", "input_state")
            }
            reference = read(HISTORY)["runs"]["rotation-K1"]["history"][-1]["train_geometries_acc10"]
            diff = d["metrics"]["legacy_known_correct"]["acc10"] - reference
            results[k].update(legacy_known_minus_K1_pp=diff, within_10pp_deficit_to_K1=diff >= -10)
    write(OUT / "outcome.json", dict(outcome=outcome, lease_seconds=total, arms=results, utc=now()))


def serve():
    validate()
    OUT.mkdir(exist_ok=True)
    (OUT / "leases").mkdir(exist_ok=True)
    with (OUT / "singleton.lock").open("a") as single:
        try:
            fcntl.flock(single, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        while True:
            total = charged()
            k, end, phase = next_chunk()
            if k is None:
                summary(phase, total)
                status(phase, lease_seconds=total)
                return
            if total >= LIMIT - 5:
                raise TimeoutError("Registered aggregate lease ceiling")
            receipt = admission()
            if not receipt:
                status(
                    "waiting_for_dicow_p0",
                    next_K=k,
                    next_step=end,
                    charged_seconds=total,
                    dependency=P0_UNIT,
                    ledger_floor=BOUND,
                )
                time.sleep(30)
                continue
            with leases(ART) as fds:
                if fds and admission() == receipt:
                    validate()
                    attempt = OUT / "leases" / f"K{k}-{end}-{time.time_ns()}"
                    attempt.mkdir()
                    cap = min(1196, int(LIMIT - total) - 4)
                    start = time.monotonic()
                    write(
                        attempt / "claim.json",
                        dict(K=k, end=end, p0_receipt=receipt, at=now(), cap_seconds=cap),
                    )
                    status(
                        "locked_preflight_and_chunk",
                        K=k,
                        end=end,
                        attempt=attempt.name,
                        previous_seconds=total,
                    )
                    proc = subprocess.run(
                        [
                            "timeout",
                            "--kill-after=2",
                            str(cap),
                            sys.executable,
                            "-IB",
                            __file__,
                            "hold",
                            str(k),
                            str(end),
                            str(attempt),
                        ],
                        pass_fds=fds,
                        env=dict(os.environ, EXPOSURE_LEASES=",".join(map(str, fds))),
                    )
                    elapsed = time.monotonic() - start
                    write(attempt / "release.json", dict(code=proc.returncode, seconds=elapsed, at=now()))
                    if proc.returncode not in (0, 75):
                        raise RuntimeError(f"Stopped with exit {proc.returncode} in {attempt}")
                    if proc.returncode == 75:
                        status("preflight_deferred", attempt=attempt.name, charged_seconds=total + elapsed)
                else:
                    status("waiting_for_shared_leases_or_p0", next_K=k, next_step=end, charged_seconds=total)
            time.sleep(30)


if __name__ == "__main__":
    if sys.argv[1:2] == ["hold"]:
        sys.exit(hold(int(sys.argv[2]), int(sys.argv[3]), Path(sys.argv[4])))
    if sys.argv[1:] != ["serve"]:
        sys.exit("Use enqueue.sh")
    try:
        serve()
    except Exception as exc:
        OUT.mkdir(exist_ok=True)
        status("stopped", reason=str(exc))
        raise
