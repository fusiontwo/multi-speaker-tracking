"""Measure batch-one azimuth inference with its actual frontend, synchronization, and decision path."""

import argparse
import json
from pathlib import Path
import os
import sys
import time
import jax
import numpy as np
from flax import nnx

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase_reference import BASE, R, OUT, save
import phase_recovery_panels as P
from phase_system import Vad, decisions, activity, gain_factors, peak_grid
from phase_spatial_feature import spectrum
from phase_spatial_readout import fuse

MODES = ("small", "physics", "small_physics", "release", "release_physics", "release_gain")


def rss(pid):
    return int((Path("/proc") / str(pid) / "status").read_text().split("VmHWM:")[1].split()[0]) * 1024


def bench(mode, backend):
    assert jax.default_backend() == backend
    cfg = json.loads((OUT / "calibration.json").read_bytes())
    scale = json.loads((P.OUT / "spatial-readout.json").read_bytes())["scale"]
    gated = mode in ("physics", "small_physics", "release_physics")
    usevad = gated or mode == "release_gain"
    cu, hm, _, u = R.import_official()
    if mode.startswith("release"):
        hp = hm.HParams()
        g, p, rest = nnx.split(cu.load_model(checkpoint_path=R.tb.CKPT, hparams=hp), nnx.Param, ...)
    elif mode == "physics":
        hp, p = hm.HParams(), {}
    else:
        hp, g, p, rest, _ = R.build(R.SMALL)
        p = P.load_params(
            BASE / "local/by_model/phasecoder/training_runs/recovery-20261211/yaw_ce-5120.npz", p
        )

    @jax.jit
    def fn(q, c, m, params):
        x = u.get_mag_phase_features(q, hparams=hp)
        z = spectrum(x, c) if gated else None
        if mode == "physics":
            return z
        a = R.forward_logits(nnx.merge(g, params, rest), x, m)[0]
        return (fuse(a, z, scale), z) if gated else a

    rng = np.random.default_rng(334)
    vad = Vad() if usevad else None
    rows = {}
    try:
        for channels in range(3, 9):
            w = rng.normal(0, 0.02, size=(1, 4000, channels)).astype("f4")
            xyz = rng.normal(0, 0.02, size=(1, channels, 3)).astype("f4")
            mpe = R.mpe_batch(xyz).astype("f4")
            # Inputs for each timed call are host arrays, weights remain resident.
            args = (w, xyz, mpe, p if mode != "physics" else {})
            lowered = fn.lower(*args)
            exe = lowered.compile()
            info = exe.memory_analysis()
            ana = lowered.cost_analysis() or exe.cost_analysis() or {}
            if isinstance(ana, list):
                ana = ana[0]

            def once():
                ts = time.perf_counter_ns()
                packets = vad(w) if usevad else None
                t1 = time.perf_counter_ns()
                q = w
                if mode == "release_gain":
                    gain = gain_factors(w, activity(packets), cfg)[cfg["gain"]]
                    q = w * gain[:, None, None].astype("f4")
                mm = R.mpe_batch(xyz).astype("f4") if mode != "physics" else mpe
                a = jax.device_get(exe(q, xyz, mm, args[3]))
                t2 = time.perf_counter_ns()
                if gated:
                    if mode == "physics":
                        z = a
                        a = np.column_stack([z, z[:, 0], np.full(len(z), -100)])
                    else:
                        a, z = a
                    k = decisions(z, packets, cfg)
                    angles = peak_grid(a, 2)
                    answer = angles[0, : k[0]]
                else:
                    answer = np.array([]) if a.argmax(1)[0] == 37 else peak_grid(a, 1)[0]
                assert np.isfinite(answer).all()
                t3 = time.perf_counter_ns()
                return np.array([t3 - ts, t1 - ts, t2 - t1, t3 - t2]) / 1e6

            for _ in range(4):
                once()
            latency = np.array([once() for _ in range(25)])
            mem = jax.devices()[0].memory_stats() or {}
            rows[channels] = dict(
                median_ms=np.median(latency, axis=0).tolist(),
                p95_total_ms=float(np.percentile(latency[:, 0], 95)),
                xla_flops=ana.get("flops"),
                xla_transcendentals=ana.get("transcendentals"),
                temporary_bytes=info.temp_size_in_bytes,
                argument_bytes=info.argument_size_in_bytes,
                output_bytes=info.output_size_in_bytes,
                process_peak_rss_bytes=rss(os.getpid()),
                vad_worker_peak_rss_bytes=rss(vad.proc.pid) if vad else 0,
                device_allocator_peak_bytes=mem.get("peak_bytes_in_use"),
            )
    finally:
        if vad:
            vad.close()
    # 16 kHz Silero JIT counterpart: 4 STFT positions then 4,2,1,1 conv positions, one 128-unit LSTM step. Eight packets.
    vad_macs = 8 * (
        4 * 258 * 256
        + 4 * 128 * 129 * 3
        + 2 * 64 * 128 * 3
        + 64 * 64 * 3
        + 128 * 64 * 3
        + 2 * 512 * 128
        + 128
    )
    return dict(
        backend=backend,
        device=str(jax.devices()[0]),
        cpu_affinity=sorted(os.sched_getaffinity(0)),
        mode=mode,
        trained_encoder_parameters=sum(x.size for x in jax.tree.leaves(p)) if mode != "physics" else 0,
        vad_parameters=243585 if usevad else 0,
        vad_fixed_stft_coefficients=66048 if usevad else 0,
        vad_approx_macs=vad_macs if usevad else 0,
        count_parameters=9 if gated else 0,
        spatial_scale_parameters=int(mode in ("small_physics", "release_physics")),
        latency_columns=["full", "vad_including_ipc", "mpe_gain_and_xla", "count_and_direction_decode"],
        channels=rows,
    )


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("backend", choices=["cpu", "gpu"])
    a.add_argument("mode", choices=MODES)
    args = a.parse_args()
    save("cost-" + args.backend + "-" + args.mode + ".json", bench(args.mode, args.backend))
