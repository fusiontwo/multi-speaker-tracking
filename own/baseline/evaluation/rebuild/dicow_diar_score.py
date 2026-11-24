"""Replay the DiCoW authors' upstream DiariZen scoring program on AMI SDM."""

from evaluation.rebuild.benchmark import registered_ids

import argparse
import json
import re
import subprocess
import sys
import hashlib
import soundfile as sf
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from lhotse import CutSet, Recording, SupervisionSet
from pyannote.core import Annotation, Segment

from evaluation.io import digest

SCORER = Path("vendor/ts_asr_whisper/utils/compute_der_between_cutsets.py")


def pcm16_checksum(path):
    with sf.SoundFile(path) as audio:
        if (
            audio.samplerate != 16000
            or audio.channels != 1
            or audio.subtype != "PCM_16"
        ):
            raise ValueError(f"Expected AMI mono 16 kHz PCM16: {path}")
        h = hashlib.sha256()
        for block in audio.blocks(65536, dtype="int16"):
            h.update(block.astype("<i2", copy=False).tobytes())
        return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("receipt", "supervisions", "predictions", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--allow-subset", action="store_true")
    parser.add_argument(
        "--waveforms",
        type=Path,
        help="Original or losslessly re-encoded mono WAVs actually used for this repeat",
    )
    args = parser.parse_args()
    files = sorted(args.predictions.glob("*.json"))
    audio = {r["session"]: r for r in json.loads(args.receipt.read_text())}
    sessions = {p.stem for p in files}
    if (
        set(audio) != registered_ids("ami")
        or not sessions
        or not sessions <= audio.keys()
        or (not args.allow_subset and (sessions != audio.keys() or len(sessions) != 16))
    ):
        raise ValueError("Missing or unregistered AMI recordings")
    if (
        digest(SCORER)
        != "a4f54713e350ed089e1dba511f4860cc920ee3526cab35d2e94991f341e01356"
    ):
        raise ValueError("Unexpected DiCoW scorer revision")
    refs = SupervisionSet.from_file(args.supervisions)
    with TemporaryDirectory() as tmp:
        base = Path(tmp)
        rttm = base / "estimated.rttm"
        cuts = {}
        with rttm.open("w") as out:
            for path in files:
                sid = path.stem
                row = json.loads(path.read_text())
                src = audio[sid]
                original = Path(src["local"])
                candidate = (
                    args.waveforms / (sid + ".wav") if args.waveforms else original
                )
                if digest(candidate) != row["audio_sha256"]:
                    raise ValueError(f"Unregistered DiariZen input for {sid}")
                if row["audio_sha256"] not in (
                    src["original_sha256"],
                    src["local_sha256"],
                ):
                    if digest(original) != src["local_sha256"] or pcm16_checksum(
                        candidate
                    ) != pcm16_checksum(original):
                        raise ValueError(f"Different AMI samples for {sid}")
                cut = Recording.from_file(candidate, recording_id=sid).to_cut()
                if (
                    cut.num_samples != src["frames"]
                    or cut.duration != row["input_seconds"]
                ):
                    raise ValueError(sid)
                cuts[sid] = cut
                annotation = Annotation(uri=sid)
                for i, r in enumerate(row["segments"]):
                    annotation[Segment(r["start"], r["end"]), i] = r["speaker"]
                annotation.write_rttm(out)
        hyps = SupervisionSet.from_rttm(rttm)
        manifests = []
        for name, segments in (("ref", refs), ("hyp", hyps)):
            manifest = base / f"{name}.jsonl"
            CutSet.from_cuts(
                replace(cut, supervisions=list(segments.find(recording_id=sid)))
                for sid, cut in cuts.items()
            ).to_file(manifest)
            manifests.append(str(manifest))
        cmd = [
            sys.executable,
            str(SCORER),
            "--ref_cutset",
            manifests[0],
            "--hyp_cutset",
            manifests[1],
            "--collar",
            "0.25",
        ]
        run = subprocess.run(cmd, capture_output=True, text=True)
        if run.returncode:
            raise RuntimeError(run.stderr)
    values = {
        k: float(v)
        for k, v in re.findall(
            r"\b(MSCE|JER|DER|Miss|FA|Conf): ([\d.eE+-]+)", run.stdout
        )
    }
    if len(values) != 6:
        raise ValueError(run.stdout)
    args.output.write_text(
        json.dumps(
            {
                "summary": values,
                "author_stdout": run.stdout,
                "recordings": len(files),
                "complete": sessions == audio.keys(),
                "scorer_sha256": digest(SCORER),
                "reference_sha256": digest(args.supervisions),
                "prediction_sha256": {p.stem: digest(p) for p in files},
                "protocol": "Original pyannote.metrics cutset scorer, inferred evaluation region, overlap included, 0.25 s total collar (0.125 s on each side of each boundary). Rates are fractions.",
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
