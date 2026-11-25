"""Verify released Far microphone averages, native labels and leakage across AliMeeting splits."""
import argparse
from collections import Counter
from itertools import combinations
import json
from pathlib import Path

from common.file_hash import sha256_file
from evaluation.io import read_jsonl
from evaluation.rebuild.additional_data import read_textgrid
from scripts.acquire_alimeeting_train_dev import CONVERTER_SHA, PARTS
from scripts.check_beyond_split_audio import pcm


def verify_split(split, receipt, manifest, official_test):
    release = json.loads(receipt.read_text())
    rows = read_jsonl(manifest)
    audio, labels = release["recordings"], release["annotations"]
    paper_size = {"train":212, "dev":8, "test":20}[split]
    test_ids = set(official_test["references"])
    if (sha256_file(manifest) != release["manifest_sha256"] or release["split"] != split
            or len(rows) != release["sessions"] or len(audio) != len(rows)
            or {r["session"] for r in rows} != set(audio) or set(audio) != set(labels)
            or release["converter_sha256"] != CONVERTER_SHA or len(test_ids) != 20):
        raise ValueError(f"AliMeeting {split} roster or manifest differs from release")
    if split == "test":
        if (set(audio) != test_ids or release["archive_sha256"] != official_test["archive_sha256"]
                or release["archive_crc64"] != official_test["archive_crc64"]):
            raise ValueError("AliMeeting test source identity differs")
    elif ((release["archive_bytes"], release["archive_crc64"]) != PARTS[split][1:3]
          or set(release["excluded_test_sessions"]) != test_ids or test_ids.intersection(audio)):
        raise ValueError(f"AliMeeting {split} release or exclusions differ")
    checked = {}
    speakers = set()
    for row in rows:
        sid = row["session"]
        source, label = audio[sid], labels[sid]
        recording, = row["recordings"]
        wave = Path(source["path"])
        grid, ref = Path(label["path"]), Path(label["rttm"])
        if (row["split"] != split or row["dataset"] != "alimeeting-far" or len(recording["audio_paths"]) != 1
                or Path(recording["audio_paths"][0]).resolve() != wave.resolve()
                or sha256_file(wave) != source["mono_sha256"] or sha256_file(grid) != label["grid_sha256"]
                or sha256_file(ref) != label["rttm_sha256"]):
            raise ValueError(f"Changed training or scoring input for {split}/{sid}")
        signal = pcm(wave)
        if (signal["sample_rate"], signal["channels"], signal["frames"], signal["int32le_pcm_sha256"]) != (
                16000, 1, source["frames"], source["mono_int32le_sha256"]):
            raise ValueError(f"Decoded source does not match eight-microphone average for {sid}")
        # Reconstruct the organizer's tier numbering and 10 ms timestamp quantization.
        turns = read_textgrid(grid)
        spk = {}
        expected = []
        for turn in turns:
            idx = spk.setdefault(turn["speaker"], str(len(spk)+1))
            start, end = (int(round(100 * round(turn[k], 2))) for k in ("start", "end"))
            expected.append((idx, start, end))
        actual = []
        for line in ref.read_text().splitlines():
            kind, file_id, _, begin, duration, _, _, tag, *_ = line.split()
            if (kind, file_id) != ("SPEAKER", sid):
                raise ValueError(f"Incorrect RTTM identity for {sid}")
            start, length = (int(round(100*float(x))) for x in (begin,duration))
            actual.append((tag, start, start+length))
        manifest_turns = [(str(t["speaker"]), round(100*t["start"]), round(100*t["end"])) for t in row["utterances"]]
        if not actual or sorted(expected) != sorted(actual) or sorted(actual) != sorted(manifest_turns):
            raise ValueError(f"Independently parsed TextGrid, native RTTM or manifest disagree for {sid}: "
                             f"{len(expected)}/{len(actual)}/{len(manifest_turns)} turns")
        speakers.update(spk)
        checked[sid] = dict(original_wave_sha256=source["original_sha256"], **signal, turns=len(actual),
                            speaker_tiers=sorted(spk), rttm_sha256=label["rttm_sha256"],
                            textgrid_sha256=label["grid_sha256"])
    return dict(recordings=checked, archive_sha256=release["archive_sha256"], receipt_sha256=sha256_file(receipt),
                sessions=len(checked), paper_sessions=paper_size, split_count_matches_paper=len(checked)==paper_size,
                hours=sum(r["frames"] for r in checked.values())/16000/3600, turns=sum(r["turns"] for r in checked.values()),
                speaker_count_histogram=dict(sorted(Counter(len(r["speaker_tiers"]) for r in checked.values()).items())),
                named_tiers=sorted(speakers))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("receipts", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--splits", nargs="+", choices=("train","dev","test"), default=["train","dev","test"])
    a = p.parse_args()
    native_test = json.loads(Path("results/audit_16/web/alimeeting_test.json").read_text())
    splits = {}
    for label in a.splits:
        filename = "ali_far_test_native_refs.json" if label=="test" else f"ali_original_{label}.json"
        manifest = Path("data_external/alimeeting_train_dev")/label/"meetings.jsonl"
        splits[label] = verify_split(label, a.receipts/filename, manifest, native_test)
    comparisons = {}
    for left, right in combinations(splits, 2):
        x,y = (splits[s] for s in (left,right))
        ids = set(x["recordings"]) & set(y["recordings"])
        identity = {}
        for key in ("original_wave_sha256", "int32le_pcm_sha256"):
            identity[key] = sorted({r[key] for r in x["recordings"].values()} & {r[key] for r in y["recordings"].values()})
        if ids or any(identity.values()):
            raise ValueError(f"AliMeeting recording reused across {left}/{right}")
        comparisons[left+"_"+right] = dict(shared_sessions=sorted(ids), shared_audio=identity,
                                            shared_named_tiers=sorted(set(x["named_tiers"]) & set(y["named_tiers"])))
    out = dict(scope="Original Far partitions, exact audio and session identity, organizer label conversion. Speaker identity comparison uses original tier strings.",
               splits=splits, overlap=comparisons)
    with a.output.open("x") as file:
        json.dump(out,file,indent=2,ensure_ascii=False)
        file.write("\n")


if __name__ == "__main__":
    main()
