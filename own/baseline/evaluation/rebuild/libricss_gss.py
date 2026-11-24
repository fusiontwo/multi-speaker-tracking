"""Apply the released GSS to seven original microphones with estimated 4-mic activity."""

import argparse
import json
from pathlib import Path
import sys
import time
import numpy as np
import soundfile as sf
from baselines.spatiospectral_diarization.run import REPOS, ROOT
from evaluation.io import digest


def activity_mask(mask, sample_count, sr, framing):
    raw = mask.read_text()
    entries = [r.split() for r in raw.splitlines() if r.strip()]
    ids = sorted({r[7] for r in entries})
    if framing == "upstream-majority":
        import paderbox as pb
        from spatiospectral_diarization.spatial_diarization.utils import convert_to_frame_wise_activities
        by_session = pb.array.interval.rttm.from_rttm_str(raw, shape=(sample_count,), sample_rate=sr)
        session, = by_session.values()
        return ids, np.stack([convert_to_frame_wise_activities(np.asarray(session[k]),
                              frame_size=1024, frame_shift=256) for k in ids])
    if framing != "center":
        raise ValueError(f"Unknown sample-to-frame rule: {framing}")
    centers = (np.arange(1 + (sample_count - 1024) // 256) * 256 + 512) / sr
    active = np.zeros((len(ids), len(centers)), bool)
    for r in entries:
        lo = float(r[3])
        hi = lo + float(r[4])
        active[ids.index(r[7]), (centers >= lo) & (centers < hi)] = True
    return ids, active


def separate_recording(mix, sr, mask, output, beamformer, initialization, activity_framing="center"):
    for repo in REPOS:
        sys.path.insert(0, str(ROOT / "vendor" / repo))
    # The pinned pb_bss release refers to the old boolean dtype alias.
    if "bool" not in np.__dict__:
        np.bool = np.bool_
    ids, active = activity_mask(mask, len(mix), sr, activity_framing)
    return separate_frames(mix, sr, ids, active, output, beamformer, initialization)


def separate_frames(mix, sr, ids, active, output, beamformer, initialization):
    from spatiospectral_diarization.extraction.gss import gss, switching_gss

    delays = np.zeros((len(ids), mix.shape[1] - 1))
    tf_init = initialization == "estimated-tf"
    if tf_init:
        from evaluation.rebuild.libricss_delays import estimate_delays
        delays, support = estimate_delays(mix, active)
    output.mkdir(parents=True, exist_ok=False)
    timing = time.perf_counter()
    segments = []
    separate = switching_gss if beamformer == "switching" else gss
    for i, speaker in enumerate(ids):
        waves, starts, _ = separate(i, mix.T, active, delays, tf_init=tf_init)
        for j, (wave, start) in enumerate(zip(waves, starts, strict=True)):
            path = output / f"speaker_{i}_segment_{j:04d}.wav"
            sf.write(path, wave, sr, subtype="FLOAT")
            segments.append(
                dict(
                    speaker=speaker,
                    start=int(start) / sr,
                    file=path.name,
                    sha256=digest(path),
                )
            )
    extra = {}
    if tf_init:
        extra = dict(initialization=initialization, estimated_delays_samples=delays.tolist(),
                     support_windows=dict(zip(ids, support, strict=True)),
                     scope="Author TF mask initialization with locally recovered seven-channel GCC-PHAT delays from estimated solo speech.")
    return segments, time.perf_counter() - timing, extra


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest", type=Path)
    p.add_argument("diarization", type=Path)
    p.add_argument("session")
    p.add_argument("output", type=Path)
    p.add_argument("--beamformer", choices=("segment", "switching"), default="segment")
    p.add_argument("--initialization", choices=("time", "estimated-tf"), default="time")
    p.add_argument("--activity-framing", choices=("center","upstream-majority"), default="center")
    a = p.parse_args()
    ref = a.diarization / a.session
    old = json.loads((ref / "receipt.json").read_text())
    mask = ref / "diarization_estimates_mm_libricss.rttm"
    session = next(
        r
        for r in map(json.loads, a.manifest.open())
        if r["dataset"] == "libricss" and r["session"] == a.session
    )
    audio = Path(session["recordings"][0]["audio_paths"][0])
    if (
        digest(audio) != old["audio_sha256"]
        or digest(mask) != old["rttm_sha256"][mask.name]
    ):
        raise ValueError("Audio or estimated mask changed")
    mix, sr = sf.read(audio, dtype="float32", always_2d=True)
    if sr != 16000 or mix.shape[1] != 7:
        raise ValueError("Expected the original seven-channel session")
    segments, seconds, extra = separate_recording(mix, sr, mask, a.output, a.beamformer, a.initialization, a.activity_framing)
    report = dict(
        session=a.session,
        beamformer=a.beamformer,
        scope="7ch GSS with author time-only initialization; paper uses unspecified initialization",
        audio_sha256=digest(audio),
        mask_sha256=digest(mask),
        seconds=seconds,
        segments=segments,
    )
    report.update(extra)
    if a.activity_framing != "center":
        report["activity_framing"] = a.activity_framing
    (a.output / "receipt.json").write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
