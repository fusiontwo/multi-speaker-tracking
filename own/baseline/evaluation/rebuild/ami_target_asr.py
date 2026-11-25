"""Apply released DiCoW to complete AMI SDM meetings with estimated DiariZen masks."""

import argparse
import hashlib
import json
import resource
from pathlib import Path

import soundfile as sf

from baselines.dicow.run import Transcriber, serialized_diarization
from evaluation.io import digest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("weights", "receipt", "activity", "output"):
        p.add_argument(k, type=Path)
    selection = p.add_mutually_exclusive_group()
    selection.add_argument("--only", help="Independently repeat one named meeting")
    selection.add_argument("--session-order", nargs="+", help="All 16 registered IDs in the requested inference order")
    p.add_argument("--compact-ctc", action="store_true", help="Size released CTC scratch by the original scored candidate count")
    p.add_argument(
        "--paper-joint",
        action="store_true",
        help="Use the v3.3 turbo joint CTC beam configuration",
    )
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    p.add_argument(
        "--waveforms",
        type=Path,
        help="Directory of SHA-verified original AMI Array1-01 WAVs named SESSION.wav",
    )
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    meetings = json.loads(a.receipt.read_text())
    from evaluation.rebuild.benchmark import registered_ids

    if len(meetings) != 16 or {r["session"] for r in meetings} != registered_ids("ami"):
        raise ValueError(
            "The input receipt must describe all registered AMI test meetings"
        )
    roster = {r["session"]: r for r in meetings}
    if a.only and a.only not in roster:
        p.error("Meeting must be in the registered cohort")
    if a.session_order and (len(a.session_order) != len(roster) or set(a.session_order) != roster.keys()):
        p.error("The explicit order must contain each of the 16 test meetings exactly once")
    ordered = ([roster[sid] for sid in a.session_order] if a.session_order
               else sorted(meetings, key=lambda r: r["frames"]))
    model = None
    weights = {p.name: digest(p) for p in sorted(a.weights.glob("*.safetensors"))}
    ctc_source = digest(Path(__file__).resolve().parents[2] / "baselines/dicow/ctc_storage.py") if a.compact_ctc else None
    if not weights:
        raise ValueError(f"Missing model tensors: {a.weights}")
    for meeting in ordered:
        sid = meeting["session"]
        if a.only and sid != a.only:
            continue
        path = a.waveforms / (sid + ".wav") if a.waveforms else Path(meeting["local"])
        source_sha = (
            meeting["original_sha256"] if a.waveforms else meeting["local_sha256"]
        )
        dst = a.output / (sid + ".json")
        mask = a.activity / (sid + ".json")
        mask_sha = digest(mask)
        if digest(path) != source_sha:
            raise ValueError(path)
        if dst.exists():
            previous = json.loads(dst.read_text())
            if (
                a.paper_joint != (previous.get("decoder") == "dicow_v3_beam_joint_diar")
                or previous["session"] != sid
                or previous["source_sha256"] != source_sha
                or previous["mask_sha256"] != mask_sha
                or previous.get("model_sha256") != weights
                or (a.paper_joint or "device" in previous) and previous.get("device") != a.device
                or previous.get("audio_seconds") != meeting["frames"] / 16000
                or previous.get("ctc_storage_sha256") != ctc_source
                or (
                    a.paper_joint
                    and (previous.get("mask_precision") != "author_rttm_milliseconds"
                         or previous.get("num_beams") != (5 if previous["timed_streams"] else None)
                         or previous.get("ctc_weight") != (.2 if previous["timed_streams"] else None)
                         or previous.get("target_batch") != 2)
                )
            ):
                raise ValueError(
                    f"Saved prediction uses different inputs or decoding settings: {dst}"
                )
            continue
        audio, rate = sf.read(path, dtype="float32")
        if rate != 16000 or len(audio) != meeting["frames"] or audio.ndim != 1:
            raise ValueError(path)
        rows = json.loads(mask.read_text())
        if rows["audio_sha256"] not in (
            meeting["original_sha256"],
            meeting["local_sha256"],
        ):
            # The runner wrote a reconstructed PCM WAV. The verified FLAC receipt
            # separately records waveform identity; validate the PCM samples here.
            import io

            orig = io.BytesIO()
            sf.write(orig, audio, rate, format="WAV", subtype="PCM_16")
            if hashlib.sha256(orig.getvalue()).hexdigest() != rows["audio_sha256"]:
                raise ValueError(
                    f"Estimated mask does not match the source recording: {sid}"
                )
        if model is None:
            model = Transcriber(a.weights, paper_joint=a.paper_joint, device=a.device, compact_ctc=a.compact_ctc)
        segments = rows["segments"]
        if a.paper_joint:
            segments = serialized_diarization(segments)
        est = model.decode(audio, segments)
        row = est | {
            "device": a.device,
            "session": sid,
            "audio_seconds": len(audio) / rate,
            "source_sha256": source_sha,
            "mask_sha256": mask_sha,
            "model_sha256": weights,
            "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        }
        if a.paper_joint:
            row["mask_precision"] = "author_rttm_milliseconds"
        if ctc_source:
            row["ctc_storage_sha256"] = ctc_source
        temp = dst.with_suffix(".partial")
        temp.write_text(json.dumps(row))
        temp.replace(dst)
        print(sid, round(est["seconds"], 1), len(est["streams"]), flush=True)


if __name__ == "__main__":
    main()
