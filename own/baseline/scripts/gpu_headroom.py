"""Run one admitted experiment while monitoring workstation memory and storage."""
import ctypes
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

MIB = 1024**2
GIB = 1024**3
RAM_RESERVE = 12 * GIB
DISK_RESERVE = 80 * GIB


class Memory(ctypes.Structure):
    _fields_ = [(name, ctypes.c_ulonglong) for name in ("total", "free", "used")]


class Utilization(ctypes.Structure):
    _fields_ = [("gpu", ctypes.c_uint), ("memory", ctypes.c_uint)]


class Gpu:
    def __init__(self):
        self.driver = ctypes.CDLL("libnvidia-ml.so.1")
        self.handle = ctypes.c_void_p()
        if self.driver.nvmlInit_v2() or self.driver.nvmlDeviceGetHandleByIndex_v2(0, ctypes.byref(self.handle)):
            raise RuntimeError("Cannot initialize the workstation GPU monitor")

    def sample(self):
        memory = Memory()
        rates = Utilization()
        if self.driver.nvmlDeviceGetMemoryInfo(self.handle, ctypes.byref(memory)):
            raise RuntimeError("Cannot read GPU memory")
        if self.driver.nvmlDeviceGetUtilizationRates(self.handle, ctypes.byref(rates)):
            raise RuntimeError("Cannot read GPU utilization")
        return memory.free, rates.gpu


def capped_command(argv):
    # Retain the original interpreter, flags, environment assignments and working directory.
    start = 0
    while start < len(argv) and Path(argv[start]).name == "env":
        start += 1
        while start < len(argv) and "=" in argv[start] and not argv[start].startswith("-"):
            start += 1
    if start >= len(argv) or not Path(argv[start]).name.startswith("python"):
        return argv
    index = start + 1
    while index < len(argv) and argv[index] in {"-u", "-B"}:
        index += 1
    if index + 1 >= len(argv) or argv[index] not in {"-m", "-c"}:
        return argv
    entry = argv[index + 1]
    patse_training = ("scripts.train_patse_dialogue_loss", "scripts.patse_offline_sources")
    if argv[index] == "-c":
        use_torch = any(name in entry for name in (
            "libricss_gss_asr", "spatialnet", "independent_spatial_replay", "mca_rttm_words", "continue_patse_training",
            *patse_training,
        )) or any(name in argv[index + 2:] for name in patse_training)
    else:
        prefixes = (
            "baselines.", "experiments.", "evaluation.rebuild.", "scripts.replay_patse_",
            "scripts.replay_mca_", "scripts.mca_whisper_loader", "scripts.repeat_mca_teacher", "scripts.replay_dixtral", "scripts.continue_patse", "scripts.replay_spatex_extrapolation", "src.training.",
        )
        # The NeMo coordinator applies the cap to its native child interpreter.
        use_torch = (entry.startswith(prefixes) or entry in patse_training) and not entry.endswith(".evaluate_nemo")
    if not use_torch:
        return argv
    wrapper = str(Path(__file__).with_name("capped_torch.py").resolve())
    return [*argv[:index], wrapper, *argv[index:]]


def host_headroom():
    with open("/proc/meminfo") as stream:
        kib = next(line.split()[1] for line in stream if line.startswith("MemAvailable:"))
    return {"ram": int(kib) * 1024, "disk": shutil.disk_usage(".").free}


def experiment_pressure():
    # systemd-oomd evaluates PSI on the user service, even when MemAvailable is high.
    group = Path("/sys/fs/cgroup") / Path(Path("/proc/self/cgroup").read_text().strip().split("::")[-1]).relative_to("/")
    experiment = next((p for p in group.parents if p.name == "msbaseline.slice"), None)
    if experiment is None:
        raise RuntimeError("Memory pressure monitoring requires the experiment slice")
    pressure = (experiment.parent/"memory.pressure").read_text().splitlines()
    full = next(float(line.split()[1].split("=")[1]) for line in pressure if line.startswith("full "))
    return full, int((experiment/"memory.current").read_text())


def stop_group(job):
    if job.poll() is not None:
        return
    try:
        os.killpg(job.pid, signal.SIGTERM)
        job.wait(timeout=2)
    except subprocess.TimeoutExpired:
        os.killpg(job.pid, signal.SIGKILL)
        job.wait()
    except ProcessLookupError:
        pass


def main(argv):
    use_gpu = argv[0] != "--cpu"
    if not use_gpu:
        argv = argv[1:]
    limits = {"ram": RAM_RESERVE, "disk": DISK_RESERVE}
    env = os.environ.copy()
    first = host_headroom()
    gpu = None
    large_asr = use_gpu and (
        "scripts.mca_whisper_loader" in argv or
        "scripts.replay_mca_whole_challenge" in argv and "recognize" in argv
    )
    large_nemo_batch = (use_gpu and "baselines.nemotron3_diarization.evaluate_nemo" in argv
                         and "--batch-size" in argv and int(argv[argv.index("--batch-size")+1]) >= 16)
    ramc_transfer = "scripts.audit_beyond_count" in argv and "magicdata-ramc" in argv
    large_cpu_model = not use_gpu and ("scripts.replay_patse_control_isolated" in argv
                                        or "baselines.diarizen.run" in argv and "cpu" in argv)
    bounded_moss = use_gpu and "evaluation.rebuild.aishell_long" in argv and "--audio-chunk-batch" in argv
    framing_replay = "scripts.reproduce_libricss_gss" in argv and "upstream-majority" in argv and "--session" in argv
    monitor_pressure = bounded_moss or framing_replay or large_cpu_model or large_asr or large_nemo_batch or ramc_transfer or any(module in argv for module in (
        "baselines.spatiospectral_diarization.paper_libriwasn", "scripts.replay_beyond_short",
    ))
    if monitor_pressure:
        pressure, charged = experiment_pressure()
        admission_limit = 19*GIB if large_nemo_batch else (21*GIB if ramc_transfer else 23*GIB)
        if large_cpu_model:
            admission_limit = (16 if "scripts.replay_patse_control_isolated" in argv else 13)*GIB
        if framing_replay:
            admission_limit = 20*GIB
            if "--workers" in argv:
                workers = int(argv[argv.index("--workers")+1])
                admission_limit -= max(0,workers-1)*GIB
        if bounded_moss:
            admission_limit = 19*GIB
        if pressure >= 15 or charged >= admission_limit:
            print(json.dumps(dict(launch_deferred=True, user_full_psi_avg10=pressure,
                                  experiment_GiB=charged/GIB)), file=sys.stderr)
            return 75
    if use_gpu:
        gpu = Gpu()
        limits["gpu"] = int(env.get("BASELINE_GPU_RESERVE_MIB", "4096")) * MIB
        if limits["gpu"] <= 0:
            raise ValueError("GPU reserve must be positive")
        first["gpu"], _ = gpu.sample()
        # Reserve additional space for the CUDA context and non-PyTorch allocations.
        budget = (first["gpu"] - limits["gpu"]) // MIB - 512
        if (large_asr or large_nemo_batch or bounded_moss) and budget < 8192:
            print(json.dumps(dict(launch_deferred=True, torch_budget_MiB=budget,
                                  required_torch_budget_MiB=8192)), file=sys.stderr)
            gpu.driver.nvmlShutdown()
            return 75
        env["BASELINE_TORCH_LIMIT_MIB"] = str(max(1, budget))
        env["CUPY_GPU_MEMORY_LIMIT"] = str(max(1, budget) * MIB)
        env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True,garbage_collection_threshold:0.75")
        argv = capped_command(argv)
    if any(first[k] <= v for k, v in limits.items()):
        print(json.dumps({"launch_deferred": True, "available_bytes": first, "reserved_bytes": limits}), file=sys.stderr)
        return 75

    start = time.monotonic()
    minima = first.copy()
    total_utilization = samples = peak_utilization = 0
    reason = None
    pressure = 0.
    job = subprocess.Popen(argv, env=env, start_new_session=True)
    try:
        while job.poll() is None:
            available = host_headroom()
            if gpu:
                available["gpu"], utilization = gpu.sample()
                total_utilization += utilization
                samples += 1
                peak_utilization = max(peak_utilization, utilization)
            if monitor_pressure:
                current, charged = experiment_pressure()
                pressure = max(pressure, current)
                if current >= 20 and charged >= 22*GIB:
                    reason = "user memory pressure during experiment"
            for key, floor in limits.items():
                minima[key] = min(minima[key], available[key])
                if available[key] < floor:
                    reason = f"{key} available below reserve"
                    break
            if reason:
                break
            time.sleep(.25)
    finally:
        stop_group(job)
        report = dict(resource_monitor=True, ram_min_available_GiB=round(minima["ram"] / GIB, 2),
                      disk_min_available_GiB=round(minima["disk"] / GIB, 2), disk_reserve_GiB=DISK_RESERVE // GIB,
                      stopped_for=reason, child_exit=job.returncode, elapsed_s=round(time.monotonic()-start, 1))
        if gpu:
            gpu.driver.nvmlShutdown()
            report.update(gpu_min_free_MiB=round(minima["gpu"] / MIB), gpu_reserve_MiB=limits["gpu"] // MIB,
                          torch_budget_MiB=budget, gpu_peak_utilization_pct=peak_utilization,
                          gpu_mean_utilization_pct=round(total_utilization / samples, 1) if samples else None)
        if monitor_pressure:
            report["user_full_psi_peak_avg10"] = pressure
        print(json.dumps(report), file=sys.stderr, flush=True)
    return 75 if reason else (128-job.returncode if job.returncode < 0 else job.returncode)


if __name__ == "__main__":
    result = main(sys.argv[1:])
    if receipt := os.environ.get("BASELINE_EXIT_RECEIPT"):
        Path(receipt).write_text(f"{result}\n")
    raise SystemExit(result)
