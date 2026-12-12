"""Serial, resumable foreground DiCoW evaluation. The default command is CPU-only plan."""
import argparse
from contextlib import ExitStack, contextmanager
import csv
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import tempfile
import time

import direct as d

GiB = 2**30
MiB = 2**20
CAP = 16 * GiB
RAM_FLOOR = 10 * GiB
CAPTURE = 31_000_000_000
OTHER_DISK = 11_000_000_000   # local directive's 42 GB free-space floor includes capture
SAMPLE_SECONDS = 5
ORDER = [(split, stage, side) for split, stages in
         [("libri3-both", ("segments", "oracle", "diar")), ("nsf", ("segments", "oracle", "diar"))]
         for stage in stages for side in "ab"]


class Deferred(RuntimeError):
    """Resources unavailable before creating an attempt."""


def now():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return json.loads(path.read_bytes())


def disk_budget(split, stage, estimate):
    if stage == "segments":
        size = estimate["estimates"]["a"][split + "/driver"]["retained_bytes"]
        scratch = 64 * MiB
    else:
        if split == "nsf":
            size = estimate["estimates"][f"nsf/{stage}"]["retained_decode_bytes_per_side"]
        else:
            key = split + ("/oracle" if stage == "oracle" else "/diar-direct")
            size = estimate["estimates"]["a"][key]["retained_bytes"]
        scratch = 256 * MiB
    # Include outputs, telemetry, converter concatenation and temporary files on the output volume.
    return dict(capture=CAPTURE, other_free_space=OTHER_DISK, output=2*size, telemetry=16*MiB, temp=scratch)


def available_ram():
    line, = [s for s in Path("/proc/meminfo").read_text().splitlines() if s.startswith("MemAvailable:")]
    return int(line.split()[1]) * 1024


def memory_group():
    path, = [s[3:] for s in Path("/proc/self/cgroup").read_text().splitlines() if s.startswith("0::")]
    return Path("/sys/fs/cgroup") / path.lstrip("/")


def cgroup_value(group, name):
    value = (group / name).read_text().strip()
    return None if value == "max" else int(value)


def budget_check(free, available, budget, stage):
    ram = (8 if stage == "segments" else 6)*GiB
    if free < sum(budget.values()):
        raise Deferred(f"disk free {free} bytes, need {sum(budget.values())}: {budget}")
    if available <= RAM_FLOOR + ram:
        raise Deferred(f"MemAvailable {available} bytes, need floor {RAM_FLOOR} plus stage allowance {ram}")


def gpu_info(index, clients=False):
    fields = "uuid,memory.total,memory.used,memory.free,utilization.gpu"
    def query(kind, columns):
        return subprocess.check_output(["nvidia-smi", "-i", str(index), f"--query-{kind}={columns}",
                                        "--format=csv,noheader,nounits"], text=True, timeout=10)
    row, = csv.reader(query("gpu", fields).splitlines(), skipinitialspace=True)
    info = dict(uuid=row[0], total_mib=int(row[1]), used_mib=int(row[2]), free_mib=int(row[3]), util_pct=int(row[4]))
    if clients:
        info["compute_pids"] = [int(p.strip()) for p in query("compute-apps", "pid").splitlines() if p.strip()]
    return info


def runtime_cuda(python, env):
    code = ("import json,torch\n"
            "if not torch.cuda.is_available() or torch.cuda.device_count() != 1:\n"
            "    raise RuntimeError('expected one visible CUDA device')\n"
            "print(json.dumps({'torch':torch.__version__,'device':torch.cuda.get_device_name(0)}))")
    out = subprocess.check_output([python, "-B", "-c", code], env=env, text=True, timeout=60)
    return json.loads(out.splitlines()[-1])


def check_gpu(info, stage):
    needed = (14 if stage == "segments" else 13)*1024
    if info["compute_pids"] or info["free_mib"] < needed:
        raise Deferred(f"GPU after both locks: need {needed} MiB and no compute clients, observed {info}")


def emit(path, data):
    row = dict(utc=now(), **data)
    encoded = json.dumps(row, separators=(",", ":"))
    with path.open("a") as stream:
        stream.write(encoded + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    print(encoded, flush=True)


def events(group):
    return {k: int(v) for k, v in (l.split() for l in (group / "memory.events").read_text().splitlines())}


def stop_child(proc):
    # A failed decoder may exit while one of its data-loader children is still alive.
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        proc.wait(timeout=8)
    except subprocess.TimeoutExpired:
        pass
    finally:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait()


@contextmanager
def worker_scratch(folder):
    # Tensor-sharing sockets are bound under TMPDIR. Keep the data on the
    # preflighted output filesystem and present a short pathname to workers.
    with tempfile.TemporaryDirectory(dir=folder) as destination, tempfile.TemporaryDirectory(dir="/tmp") as alias:
        short = Path(alias) / "d"
        short.symlink_to(Path(destination).resolve(), target_is_directory=True)
        yield str(short)


def child_oom_preference():
    # In the capped service, prefer the large stage child over the small coordinator on OOM.
    path = Path("/proc/self/oom_score_adj")
    path.write_text(str(max(500, int(path.read_text()))))


def run_child(cmd, env, folder, name, group, gpu, initial, stats):
    log = folder / f"{name}.log"
    start = previous = time.monotonic()
    last_util = initial["util_pct"] if gpu is not None else 0
    with log.open("x") as stream, log.open(errors="replace") as reader, (folder / "samples.jsonl").open("a") as samples:
        proc = subprocess.Popen(cmd, cwd=folder, env=env, stdout=stream, stderr=subprocess.STDOUT,
                                start_new_session=True, preexec_fn=child_oom_preference)
        try:
            while True:
                mem = cgroup_value(group, "memory.current")
                ram = available_ram()
                free = shutil.disk_usage(folder).free
                t = time.monotonic()
                sample = dict(utc=now(), child=name, cgroup_bytes=mem, available_ram_bytes=ram, disk_free_bytes=free)
                stats["peak_sampled_cgroup_bytes"] = max(stats["peak_sampled_cgroup_bytes"], mem)
                stats["min_available_ram_bytes"] = min(stats["min_available_ram_bytes"], ram)
                stats["min_disk_free_bytes"] = min(stats["min_disk_free_bytes"], free)
                if gpu is not None:
                    info = gpu_info(gpu)
                    sample.update(info)
                    stats["peak_sampled_board_mib"] = max(stats["peak_sampled_board_mib"], info["used_mib"])
                    stats["board_util_hours_estimate"] += (t-previous)*last_util/360000
                    last_util = info["util_pct"]
                previous = t
                samples.write(json.dumps(sample) + "\n")
                samples.flush()
                messages = reader.read()
                if "AF_UNIX path too long" in messages:
                    raise RuntimeError(f"{name}: data-loader IPC socket pathname exceeds the AF_UNIX limit")
                if name == "driver" and "Failed to process cut" in messages:
                    raise RuntimeError("release driver reported a failed cut; stopping the incomplete stage")
                if ram <= RAM_FLOOR or free < CAPTURE + OTHER_DISK:
                    raise RuntimeError(f"live host resource floor reached: {sample}")
                if proc.poll() is not None:
                    break
                try:
                    proc.wait(timeout=SAMPLE_SECONDS)
                except subprocess.TimeoutExpired:
                    pass
            if proc.returncode:
                raise RuntimeError(f"{name} exited {proc.returncode}, see {log}")
        finally:
            stop_child(proc)
            elapsed = time.monotonic()-start
            stats["process_seconds"] += elapsed
            if gpu is not None:
                stats["gpu_process_hours"] += elapsed/3600


def attempts(parent, stage):
    return sorted((p for p in parent.glob(stage+"-*") if p.is_dir() and p.name[len(stage)+1:].isdigit()),
                  key=lambda p: int(p.name[len(stage)+1:]))


def identity(split, side, inputs, tree):
    return dict(split=split, installation=side, inputs=inputs, tree=str(tree), commit=d.COMMIT,
                tool_sha256=d.sha(d.__file__))


def verify(folder, stage, ident, ref, pairs, masks, models, installation):
    r = read(folder / "result.json")
    d.require(all(r.get(k) == v for k, v in ident.items()), "stale stage identity")
    d.require(r.get("models") == models, "stage model pins")
    cmd = d.commands(installation, ref, folder if stage == "segments" else (masks or folder))
    if stage == "segments":
        d.require(read(folder / "commands.json") == {k: cmd[k] for k in ("driver", "convert")}, "segment commands")
        d.require(r["segments"] == d.check_segments(folder, ref, pairs), "segment artifacts changed")
    else:
        d.require(r.get("mode") == stage and read(folder / "command.json") == cmd[stage], "decode command or condition")
        if stage == "diar":
            d.require(r.get("driver_receipt_sha256") == d.sha(masks / "result.json")
                      and r.get("mask_sha256") == d.sha(masks / ref.name), "different driver")
        score = d.score(folder / "decode.log", folder, pairs)
        d.require(all(r.get(k) == v for k, v in score.items()), "score artifacts changed")


def choose(parent, stage, validate, retry):
    previous = attempts(parent, stage)
    errors = []
    for p in reversed(previous):
        try:
            validate(p)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            errors.append(f"{p.name}: {exc}")
        else:
            return p, True
    if errors and not retry:
        raise RuntimeError("existing unsuccessful/incomplete attempt; explicit retry required: " + "; ".join(errors))
    n = int(previous[-1].name.split("-")[-1])+1 if previous else 1
    return parent / f"{stage}-{n}", False


def perform(key, cache, masks, args, journal):
    split, stage, side = key
    ref, pairs, inputs = cache["rosters"][split]
    installation = cache["installs"][side]
    parent = d.WORK / side / split
    models = cache["models"][stage == "segments"]
    ident = identity(split, side, inputs, installation[0])
    label = "/".join(key)
    def validate_driver():
        verify(masks, "segments", ident, ref, pairs, None, cache["models"][True], installation)
        return d.sha(masks / "result.json")

    driver_hash = validate_driver() if stage == "diar" else None
    folder, reused = choose(parent, stage,
        lambda p: verify(p, stage, ident, ref, pairs, masks, models, installation), label in args.retry)
    if reused:
        return folder, "reused", {}
    group = cache["group"]
    budget = disk_budget(split, stage, cache["estimate"])
    with ExitStack() as locks:
        for name in ("large-gpu.lock", "dicow-second-gpu.lock"):
            lock = locks.enter_context((d.ROOT / name).open("a"))
            fcntl.flock(lock, fcntl.LOCK_EX)
        ram, free = available_ram(), shutil.disk_usage(d.WORK).free
        budget_check(free, ram, budget, stage)
        gpu = gpu_info(args.gpu, clients=True)
        check_gpu(gpu, stage)
        if driver_hash:
            d.require(validate_driver() == driver_hash, "driver changed during lease wait")
        is_driver = stage == "segments"
        env = d.environment(installation[0], side, folder, driver=is_driver)
        env["CUDA_VISIBLE_DEVICES"] = gpu["uuid"]
        if is_driver and split == "nsf":
            env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
        try:
            runtime = runtime_cuda(installation[2 if is_driver else 1], env)
        except (OSError, subprocess.SubprocessError, ValueError) as exc:
            raise Deferred(f"CUDA preflight failed in {side}/{stage}: {exc}") from exc
        folder.mkdir(parents=True, exist_ok=False)
        before = events(group)
        start = time.monotonic()
        stats = dict(process_seconds=0.0, gpu_process_hours=0.0, board_util_hours_estimate=0.0,
                     peak_sampled_board_mib=gpu["used_mib"], peak_sampled_cgroup_bytes=0,
                     min_available_ram_bytes=ram, min_disk_free_bytes=free)
        emit(journal, dict(stage=label, status="started", attempt=str(folder), byte_budget=budget,
                           free_bytes=free, available_ram_bytes=ram, gpu_after_locks=gpu, runtime=runtime))
        try:
            cmd = d.commands(installation, ref, folder if is_driver else (masks or folder))
            with worker_scratch(folder) as scratch:
                env["TMPDIR"] = scratch
                if is_driver:
                    d.write(folder/"commands.json", {k: cmd[k] for k in ("driver", "convert")})
                    run_child(cmd["driver"], env, folder, "driver", group, args.gpu, gpu, stats)
                    d.require("Failed to process cut" not in (folder/"driver.log").read_text(errors="replace"),
                              "driver skipped cuts; inspect driver.log for batch-size/OOM errors")
                    run_child(cmd["convert"], env, folder, "convert", group, None, None, stats)
                    fields = dict(segments=d.check_segments(folder, ref, pairs))
                else:
                    d.write(folder/"command.json", cmd[stage])
                    run_child(cmd[stage], env, folder, "decode", group, args.gpu, gpu, stats)
                    fields = dict(mode=stage, **d.score(folder/"decode.log", folder, pairs))
                    if masks:
                        receipt = masks / "result.json"
                        d.require(validate_driver() == driver_hash, "driver changed during decode")
                        fields.update(driver_receipt=str(receipt), driver_receipt_sha256=driver_hash, **read(receipt)["segments"])
            fields.update(runtime_env={k: env.get(k) for k in ("CUDA_VISIBLE_DEVICES", "PYTORCH_CUDA_ALLOC_CONF",
                                                                "PYTORCH_ALLOC_CONF", "HF_HUB_OFFLINE")})
            d.write(folder/"result.pending", dict(**ident, models=models, **fields, batch_sha256=d.sha(__file__),
                    seconds=stats["process_seconds"], retained_before_receipt=d.footprint(folder)))
            (folder/"result.pending").rename(folder/"result.json")
        except Exception as exc:
            messages = [str(exc)]
            for log in folder.glob("*.log"):
                with log.open(errors="replace") as stream:
                    for line in stream:
                        if any(word in line.lower() for word in ("out of memory", "outofmemory", "batch_size ( 32) is probably too large")):
                            messages.append(line.strip()[-1500:])
                            break
            failed = dict(reason=str(exc), diagnostic=messages, oom_or_batch_memory_error=(
                len(messages) > 1 or events(group).get("oom_kill", 0) > before.get("oom_kill", 0)))
            d.write(folder/"failure.json", failed)
            raise RuntimeError(f"{folder}: {failed}") from exc
        finally:
            stats["stage_hours"] = (time.monotonic()-start)/3600
            after = events(group)
            stats["memory_events_delta"] = {k: after[k]-v for k,v in before.items()}
            d.write(folder/"telemetry.json", stats)
            emit(journal, dict(stage=label, status="telemetry", attempt=str(folder), **stats))
    return folder, "completed", stats


def sequence(run, report):
    masks = {}
    statuses = {}
    for split, stage, side in ORDER:
        key = (split, stage, side)
        label = "/".join(key)
        if stage == "diar" and (split,side) not in masks:
            status = "blocked_driver"
            report(dict(stage=label, status=status))
        else:
            try:
                folder, status, _ = run(key, masks.get((split,side)) if stage=="diar" else None)
                if stage == "segments":
                    masks[split,side] = folder
                report(dict(stage=label, status=status, attempt=str(folder)))
            except Exception as exc:
                status = "deferred" if isinstance(exc, Deferred) else "failed"
                report(dict(stage=label, status=status, reason=str(exc)))
        statuses[label] = status
    return statuses


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("plan","run"), default="plan", nargs="?")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--retry", choices=["/".join(k) for k in ORDER], action="append", default=[],
                        help="after diagnosing a failed stage, permit one fresh attempt for this key")
    args = parser.parse_args()
    estimate = read(Path(__file__).with_name("resources.json"))
    group = memory_group()
    free, ram = shutil.disk_usage(d.ROOT/"outputs").free, available_ram()
    plan = []
    for split, stage, side in ORDER:
        budget = disk_budget(split,stage,estimate)
        try:
            budget_check(free,ram,budget,stage)
            gate = "fits"
        except Deferred as exc:
            gate = str(exc)
        plan.append(dict(stage="/".join((split,stage,side)), budget=budget, needed_bytes=sum(budget.values()), host_gate=gate))
    cap = cgroup_value(group,"memory.max")
    swap = cgroup_value(group,"memory.swap.max")
    total_budget = (CAPTURE + OTHER_DISK + sum(p["budget"]["output"] + p["budget"]["telemetry"] for p in plan)
                    + max(p["budget"]["temp"] for p in plan))
    info = dict(full_serial_budget_bytes=total_budget, full_serial_fits=(free >= total_budget),
                ram_floor_bytes=RAM_FLOOR, ram_stage_allowance_bytes={"segments":8*GiB, "decode":6*GiB},
                free_bytes=free, mem_available_bytes=ram, cgroup=str(group), memory_max_bytes=cap,
                memory_swap_max_bytes=swap, stage_plan=plan)
    if args.mode == "plan":
        print(json.dumps(info, indent=2))
        return 0
    d.require(cap is not None and 0 < cap <= CAP and swap == 0, "run in a MemoryMax<=16G, MemorySwapMax=0 service")
    d.require(cgroup_value(group,"memory.oom.group") == 0, "service requires OOMPolicy=continue")
    d.WORK.mkdir(parents=True, exist_ok=True)
    with (d.WORK / "batch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        ledger = Path(tempfile.mkdtemp(prefix="batch-", dir=d.WORK))
        journal = ledger/"events.jsonl"
        d.write(ledger/"plan.json",info)
        # Resolve each split/installation only when needed so a missing dependency cannot block other rows.
        cache = dict(group=group, estimate=estimate, installs={}, rosters={}, models={})
        def run(key, masks):
            split, stage, side = key
            if available_ram() <= RAM_FLOOR:
                raise Deferred("host RAM below floor before input validation")
            if split not in cache["rosters"]:
                cache["rosters"][split] = d.roster(split)
            if side not in cache["installs"]:
                cache["installs"][side] = d.install(side)
            driver = stage == "segments"
            if driver not in cache["models"]:
                cache["models"][driver] = d.check_models(driver)
            return perform(key, cache, masks, args, journal)
        start = time.monotonic()
        statuses = sequence(run, lambda row: emit(journal,row))
        rows = [json.loads(line) for line in journal.read_text().splitlines()]
        measured = [r for r in rows if r["status"]=="telemetry"]
        totals = dict(wall_hours=(time.monotonic()-start)/3600, gpu_process_hours=sum(r["gpu_process_hours"] for r in measured),
                      peak_sampled_board_mib=max((r["peak_sampled_board_mib"] for r in measured), default=None),
                      peak_sampled_cgroup_bytes=max((r["peak_sampled_cgroup_bytes"] for r in measured), default=None))
        totals["board_util_hours_estimate"] = sum(r["board_util_hours_estimate"] for r in measured)
        totals["stage_hours_after_preflight"] = sum(r["stage_hours"] for r in measured)
        d.write(ledger/"summary.json",dict(statuses=statuses, **totals))
        print(json.dumps(dict(ledger=str(ledger), **totals)),flush=True)
        return int(any(s not in ("completed","reused") for s in statuses.values()))


if __name__ == "__main__":
    raise SystemExit(main())
