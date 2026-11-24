"""Score full Community-1 test runs with both available references at fixed, zero-collar settings."""
import argparse
from importlib.metadata import version
import json
from pathlib import Path

import soundfile as sf

from evaluation.io import digest, read_rttm_recording
from evaluation.rebuild.additional_data import read_textgrid


def corpus(name, far_mean=None):
    if name == "ali":
        root = Path("data_external/alimeeting_test")
        receipt = Path("results/audit_16/web/alimeeting_test.json")
        release = json.loads(receipt.read_text())
        rows = {}
        for member, audio in release["audio"].items():
            if "/Test_Ali_far/" not in member:
                continue
            sid = Path(member).stem.rsplit("_", 1)[0]
            grid = f"Test_Ali/Test_Ali_far/textgrid_dir/{sid}.TextGrid"
            aligned = release["references"][sid]
            if audio["kept_channel"] != 0 or audio["channels"] != 8 or sid in rows:
                raise ValueError(f"Expected one original first-channel capture per AliMeeting: {sid}")
            rows[sid] = ((Path(audio["path"]), audio["flac_sha256"]), {
                "publisher_TextGrid": (root / "other" / grid, release["annotations"][grid]),
                "forced_alignment": (Path(aligned["path"]), aligned["sha256"]),
            })
    else:
        root = Path("data_external/aishell4")
        receipt = root / "receipt.json"
        files = {r["file"]: r for r in json.loads(receipt.read_text())["files"]}
        rows = {}
        for name, audio in files.items():
            if not name.startswith("test/wav/"):
                continue
            sid = Path(name).stem
            base = "test/TextGrid/" + sid
            if audio["channels"] != 8 or sid in rows:
                raise ValueError(f"Expected full eight-channel AISHELL-4 audio: {sid}")
            rows[sid] = ((root / name, audio["sha256"]), {
                "publisher_RTTM": (root / (base + ".rttm"), files[base + ".rttm"]["sha256"]),
                "publisher_TextGrid": (root / (base + ".TextGrid"), files[base + ".TextGrid"]["sha256"]),
            })
    if len(rows) != 20:
        raise ValueError("Expected twenty complete original test meetings")
    if far_mean is not None:
        if name != "ali":
            raise ValueError("The eight-microphone mean comparison requires AliMeeting")
        restored = json.loads(far_mean.read_text())
        original = release
        if (restored["original_archive_receipt_sha256"] != digest(receipt)
                or set(restored["recordings"]) != set(rows)):
            raise ValueError("Different original archive or incomplete mean-input rows")
        for sid,r in restored["recordings"].items():
            member = original["audio"][r["member"]]
            if (Path(r["member"]).stem.rsplit("_",1)[0] != sid or member["channels"] != 8
                    or member["archive_member_sha256"] != r["original_sha256"]
                    or member["frames"] != r["frames"]):
                raise ValueError(f"Different original AliMeeting source for {sid}")
            rows[sid] = ((Path(r["path"]), r["mono_sha256"]), rows[sid][1])
    return receipt, rows


def annotation(sid, turns):
    from pyannote.core import Annotation, Segment

    result = Annotation(uri=sid)
    for index, turn in enumerate(turns):
        result[Segment(turn["start"], turn["end"]), index] = turn["speaker"]
    return result


def score(dataset, directory, far_mean=None):
    from pyannote.core import Segment, Timeline
    from pyannote.metrics.diarization import DiarizationErrorRate

    receipt, roster = corpus(dataset,far_mean)
    if {p.stem for p in directory.glob("*.json")} != set(roster):
        raise ValueError("Incomplete test predictions")
    scorers = {}
    meetings = {}
    for sid, ((wave, wave_hash), refs) in sorted(roster.items()):
        path = directory / (sid + ".json")
        pred = json.loads(path.read_text())
        info = sf.info(wave)
        if (pred["audio"] != sid + ".flac" or pred["audio_sha256"] != wave_hash or digest(wave) != wave_hash
                or pred["input_seconds"] != info.duration or info.channels != (1 if dataset == "ali" else 8)):
            raise ValueError(f"Prediction and publisher input differ: {sid}")
        hyp = annotation(sid, pred["segments"])
        uem = Timeline([Segment(0, info.duration)], uri=sid)
        row = dict(prediction_sha256=digest(path), source_sha256=wave_hash, seconds=info.duration, references={})
        for key, (ref, expected) in refs.items():
            if digest(ref) != expected:
                raise ValueError(f"Reference changed: {ref}")
            turns = read_textgrid(ref) if ref.suffix == ".TextGrid" else read_rttm_recording(ref, sid)
            if not turns:
                raise ValueError(f"Empty reference: {ref}")
            if key not in scorers:
                scorers[key] = DiarizationErrorRate(collar=0.0, skip_overlap=False)
            components = scorers[key](annotation(sid, turns), hyp, uem=uem, detailed=True)
            row["references"][key] = dict(sha256=expected, turns=len(turns), components=components)
        meetings[sid] = row
    result = dict(dataset=dataset, release_receipt_sha256=digest(receipt), pyannote_metrics=version("pyannote.metrics"),
                primary_reference="publisher_TextGrid" if dataset == "ali" else "publisher_RTTM",
                audio="first physical microphone" if dataset == "ali" else "official pipeline on eight-channel audio",
                collar=0., skip_overlap=False, oracle_count=False, uem="entire recording",
                DER_percent={key:100*abs(metric) for key,metric in scorers.items()}, meetings=meetings)
    if far_mean is not None:
        result.update(audio="exact arithmetic mean of eight far-field microphones",mean_input_receipt_sha256=digest(far_mean))
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", choices=["aishell","ali"])
    p.add_argument("predictions", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--far-mean",type=Path)
    a = p.parse_args()
    result = score(a.dataset, a.predictions, a.far_mean)
    with a.out.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(json.dumps(result["DER_percent"]))
