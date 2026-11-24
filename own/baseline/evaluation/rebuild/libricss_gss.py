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


def separate_recording(mix, sr, mask, output, beamformer, initialization, activity_framing="center", resume=None):
    for repo in REPOS:
        sys.path.insert(0, str(ROOT / "vendor" / repo))
    # The pinned pb_bss release refers to the old boolean dtype alias.
    if "bool" not in np.__dict__:
        np.bool = np.bool_
    ids, active = activity_mask(mask, len(mix), sr, activity_framing)
    return separate_frames(mix, sr, ids, active, output, beamformer, initialization, resume)


def separate_frames(mix, sr, ids, active, output, beamformer, initialization, resume=None):
    from spatiospectral_diarization.extraction.gss import gss, switching_gss

    delays = np.zeros((len(ids), mix.shape[1] - 1))
    tf_init = initialization == "estimated-tf"
    if tf_init:
        from evaluation.rebuild.libricss_delays import estimate_delays
        delays, support = estimate_delays(mix, active)
    output.mkdir(parents=True, exist_ok=resume is not None)
    if resume is not None:
        from importlib.metadata import version
        from spatiospectral_diarization.extraction import gss as module
        contract = dict(inputs=resume, speakers=ids, beamformer=beamformer, initialization=initialization,
                        runner=digest(__file__), upstream=digest(module.__file__),
                        versions={pkg:version(pkg) for pkg in ("numpy","scipy","soundfile")})
        registration = output/".inputs.json"
        if registration.exists() and json.loads(registration.read_text()) != contract:
            raise ValueError("Cannot combine GSS speakers with different inputs, settings or code")
        if not registration.exists():
            if any(path != registration.with_suffix(".tmp") for path in output.iterdir()):
                raise ValueError("Unregistered GSS speaker directory")
            write_receipt(registration,contract)
    timing = time.perf_counter()
    completed_seconds = 0.
    segments = []
    separate = switching_gss if beamformer == "switching" else gss
    for i, speaker in enumerate(ids):
        record = output/f".speaker_{i}.json"
        if resume is not None and record.exists():
            saved = json.loads(record.read_text())
            waves_on_disk = {path.name for path in output.glob(f"speaker_{i}_segment_*.wav")}
            if (saved["speaker"] != speaker or waves_on_disk != {s["file"] for s in saved["segments"]}
                    or any(seg["speaker"] != speaker or seg["file"] != f"speaker_{i}_segment_{j:04d}.wav"
                           or digest(output/seg["file"]) != seg["sha256"] for j,seg in enumerate(saved["segments"]))):
                raise ValueError(f"Changed saved GSS speaker {speaker}")
            segments.extend(saved["segments"])
            completed_seconds += saved["seconds"]
            continue
        begin = time.perf_counter()
        first = len(segments)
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
        if resume is not None:
            seconds = time.perf_counter()-begin
            write_receipt(record,dict(speaker=speaker,segments=segments[first:],seconds=seconds))
            completed_seconds += seconds
    extra = {}
    if tf_init:
        extra = dict(initialization=initialization, estimated_delays_samples=delays.tolist(),
                     support_windows=dict(zip(ids, support, strict=True)),
                     scope="Author TF mask initialization with locally recovered seven-channel GCC-PHAT delays from estimated solo speech.")
    return segments, completed_seconds if resume is not None else time.perf_counter() - timing, extra


def write_receipt(path, value):
    draft = path.with_suffix(".tmp")
    draft.write_text(json.dumps(value,indent=2)+"\n")
    draft.replace(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--resume-speakers", action="store_true")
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
    resume = dict(audio=old["audio_sha256"], mask=old["rttm_sha256"][mask.name], framing=a.activity_framing,
                  session=a.session) if a.resume_speakers else None
    segments, seconds, extra = separate_recording(mix, sr, mask, a.output, a.beamformer, a.initialization,
                                                 a.activity_framing, resume)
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
