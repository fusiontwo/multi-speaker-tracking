"""Render the two headset conditions from individual PCM tracks with repeatable SoX dithering."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile

import soundfile as sf

from nemo_inputs import DATA, hash_file


def render(condition, output, sox):
    folder = output / condition
    folder.mkdir(parents=True, exist_ok=True)
    ali = condition == "ali-near"
    source = DATA / "nemotron-eval" / ("ali-mhm.json" if ali else "mhm.json")
    entries = json.loads(source.read_bytes())
    by_meeting = {}
    manifest = []
    for r in entries:
        meeting = Path(r["file"]).stem
        uid = r["session"]
        if meeting not in by_meeting:
            if ali:
                tracks = [DATA / "alimeeting/near" / t["source"] for t in r["headsets"]]
            else:
                root = (
                    DATA
                    / "nsf-close/benchmark-datasets/eval_set/240629.1_eval_small_with_GT/MTG"
                )
                tracks = [
                    root / meeting / "close_talk" / (t + ".wav") for t in r["headsets"]
                ]
            mixed = folder / (meeting + ".wav")
            with tempfile.TemporaryDirectory(dir=folder) as temporary:
                waves = []
                for p in tracks:
                    info = sf.info(p)
                    assert (info.channels, info.samplerate, info.subtype) == (
                        1,
                        16000,
                        "PCM_16",
                    )
                    if p.suffix == ".flac":
                        wav = Path(temporary) / (p.stem + ".wav")
                        with sf.SoundFile(wav, "w", 16000, 1, subtype="PCM_16") as dest:
                            for block in sf.blocks(p, blocksize=65536, dtype="int16"):
                                dest.write(block)
                        waves.append(wav)
                    else:
                        waves.append(p)
                candidate = Path(temporary) / "mix.wav"
                subprocess.run([sox, "-R", "-m", *waves, candidate], check=True)
                assert sf.info(candidate).frames == r["frames"]
                os.replace(candidate, mixed)
            by_meeting[meeting] = dict(
                tracks={str(p): hash_file(p) for p in tracks},
                output=str(mixed),
                sha256=hash_file(mixed),
            )
        wave = folder / (uid + ".wav")
        if wave.stem != meeting:
            wave.unlink(missing_ok=True)
            wave.symlink_to(meeting + ".wav")
        assert hash_file(Path(r["ref"])) == r["reference_sha256"]
        manifest.append(
            dict(
                audio_filepath=str(wave),
                rttm_filepath=r["ref"],
                duration=r["frames"] / 16000,
                offset=0,
                text="-",
                label="infer",
            )
        )
    assert (
        len(manifest)
        == len({r["audio_filepath"] for r in manifest})
        == (20 if ali else 160)
    )
    assert len(by_meeting) == (20 if ali else 80)
    (folder / "audio.jsonl").write_text("".join(json.dumps(r) + "\n" for r in manifest))
    (folder / "mixes.json").write_text(
        json.dumps(
            dict(
                sox=subprocess.check_output([sox, "--version"], text=True).strip(),
                options=["-R", "-m"],
                recordings=by_meeting,
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--sox", default="sox")
    args = parser.parse_args()
    for condition in ("ali-near", "nsf-mhm"):
        render(condition, args.output.resolve(), args.sox)
