"""Resource snapshots for the native card launcher. All capacity comparisons use bytes."""
import ctypes
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

MIB = 2**20
GIB = 2**30
MIN_CAPACITY = 24_000_000_000
MIN_FREE = 22 * GIB
CAPTURE_RESERVE = 31_000_000_000
CAPTURE_RATE = 16_000 * 16 * 4
INFER_SECONDS = 3600
SCORE_SECONDS = 300


class Refused(Exception):
    def __init__(self, receipt):
        self.receipt = receipt
        super().__init__(", ".join(receipt["reasons"]))


def memory_reading(total, free):
    if not 0 <= free <= total:
        raise ValueError(f"Invalid device memory reading: {free} free of {total}")
    return dict(total_bytes=total, free_bytes=free, total_MiB=total // MIB, free_MiB=free // MIB,
                minimum_total_bytes=MIN_CAPACITY, minimum_free_bytes=MIN_FREE, minimum_free_MiB=MIN_FREE // MIB)


def device_reasons(reading):
    reasons = []
    if reading["total_bytes"] < MIN_CAPACITY:
        reasons.append("device capacity below decimal 24 GB")
    if reading["free_bytes"] < MIN_FREE:
        reasons.append("insufficient free VRAM")
    return reasons


def nvml_memory(uuid):
    # nvidia-smi rounds to integer MiB, which straddles the decimal 24 GB boundary.
    class MemoryV2(ctypes.Structure):
        _fields_ = [("version", ctypes.c_uint)] + [
            (name, ctypes.c_ulonglong) for name in ("total", "reserved", "free", "used")]

    lib = ctypes.CDLL("libnvidia-ml.so.1")
    def check(code):
        if code:
            raise RuntimeError(f"NVML query failed with status {code}")
    check(lib.nvmlInit_v2())
    try:
        handle = ctypes.c_void_p()
        check(lib.nvmlDeviceGetHandleByUUID(uuid.encode(), ctypes.byref(handle)))
        mem = MemoryV2(version=ctypes.sizeof(MemoryV2) | (2 << 24))
        check(lib.nvmlDeviceGetMemoryInfo_v2(handle, ctypes.byref(mem)))
        return memory_reading(mem.total, mem.free)
    finally:
        check(lib.nvmlShutdown())


def gpu_snapshot(selector):
    def query(device, fields):
        return subprocess.check_output(["nvidia-smi", "-i", device, fields, "--format=csv,noheader,nounits"],
                                       text=True, timeout=10).strip()
    uuid, name, driver = query(selector, "--query-gpu=uuid,name,driver_version").split(", ")
    pids = [int(pid) for pid in query(uuid, "--query-compute-apps=pid").splitlines()]
    return dict(uuid=uuid, name=name, driver=driver, compute_pids=pids, **nvml_memory(uuid))


def torch_snapshot(cuda):
    if cuda.device_count() != 1:
        raise ValueError("Expected exactly one CUDA device in the locked interpreter")
    props = cuda.get_device_properties(0)
    free, runtime_total = cuda.mem_get_info(0)
    return dict(**memory_reading(props.total_memory, free), runtime_total_bytes=runtime_total,
                bf16_supported=cuda.is_bf16_supported())


def cpu_ticks():
    ticks = {}
    for line in Path("/proc/stat").read_text().splitlines():
        fields = line.split()
        if fields[0].startswith("cpu") and fields[0][3:].isdigit():
            times = list(map(int, fields[1:9]))  # guest time is already in user/nice
            ticks[int(fields[0][3:])] = (sum(times), times[3])
    return ticks


def cpu_snapshot():
    first = cpu_ticks()
    time.sleep(0.5)
    idle = {}
    for cpu, (total, unused) in cpu_ticks().items():
        if cpu in first and total > first[cpu][0]:
            idle[cpu] = (unused - first[cpu][1]) / (total - first[cpu][0])
    allowed = os.sched_getaffinity(0)
    return dict(allowed_cpus=sorted(allowed), host_idle_cpus=sum(idle.values()),
                allowed_idle_cpus=sum(idle.get(cpu, 0) for cpu in allowed),
                required_host_idle_cpus=2)


def volume(path):
    path = path.resolve()
    while not path.exists():
        path = path.parent
    return path.stat().st_dev, str(path), shutil.disk_usage(path).free


def disk_snapshot(output, scratch, capture, seconds):
    budgets = {}
    for key, path, size in (("output", output, 1_000_000_000), ("scratch", scratch, 1_000_000_000),
                            ("capture_reserve", capture, CAPTURE_RESERVE),
                            ("concurrent_capture", capture, CAPTURE_RATE * seconds)):
        dev, location, free = volume(path)
        row = budgets.setdefault(dev, dict(path=location, free_bytes=free, budget_bytes={}))
        row["budget_bytes"][key] = size
    for row in budgets.values():
        row["required_bytes"] = sum(row["budget_bytes"].values())
    return list(budgets.values())


def host_snapshot(output, scratch, capture, seconds):
    mem = next(s for s in Path("/proc/meminfo").read_text().splitlines() if s.startswith("MemAvailable:"))
    return dict(cpu=cpu_snapshot(), available_ram_bytes=int(mem.split()[1])*1024, required_ram_bytes=22*GIB,
                volumes=disk_snapshot(output, scratch, capture, seconds), capture_window_seconds=seconds)


def admission(stage, host, gpu=None, runtime=None):
    reasons = []
    if gpu is not None:
        reasons.extend(device_reasons(gpu))
        if gpu["compute_pids"]:
            reasons.append("selected GPU has an active compute client")
    if runtime is not None:
        reasons.extend("PyTorch: " + r for r in device_reasons(runtime))
        if not runtime["bf16_supported"]:
            reasons.append("locked PyTorch lacks BF16 support")
    if host["available_ram_bytes"] < host["required_ram_bytes"]:
        reasons.append("insufficient available host RAM")
    cpu = host["cpu"]
    if cpu["host_idle_cpus"] < cpu["required_host_idle_cpus"] or cpu["allowed_idle_cpus"] <= 0:
        reasons.append("insufficient idle CPU for work and capture")
    for row in host["volumes"]:
        if row["free_bytes"] < row["required_bytes"]:
            reasons.append("insufficient disk space on " + row["path"])
    receipt = dict(stage=stage, observed_unix_s=time.time(), eligible=not reasons, reasons=reasons, host=host)
    if gpu is not None:
        receipt["hardware"] = gpu
    if runtime is not None:
        receipt["torch_cuda"] = runtime
    if reasons:
        raise Refused(receipt)
    return receipt


if __name__ == "__main__":
    import torch
    print(json.dumps(torch_snapshot(torch.cuda)))
