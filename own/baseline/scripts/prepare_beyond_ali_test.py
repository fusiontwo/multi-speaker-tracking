"""Register the organizer's TextGrids and the original eight-channel means for all AliMeeting tests."""
import argparse
import json
from pathlib import Path

from evaluation.io import digest, write_jsonl
from scripts.acquire_aishell4_training import save
from scripts.acquire_alimeeting_train_dev import CONVERTER_SHA, CONVERTER, organizer_converter, organizer_rttm
from scripts.prepare_beyond_domains import meeting
from scripts.score_community_corpora import corpus


def prepare(directory, means, output):
    directory.mkdir(parents=True, exist_ok=True)
    original, roster = corpus("ali", means)
    release = json.loads(original.read_text())
    waves = json.loads(means.read_text())["recordings"]
    converter = organizer_converter(directory)
    annotations, rows = {}, []
    for sid, ((path, wav_sha), references) in sorted(roster.items()):
        grid, grid_sha = references["publisher_TextGrid"]
        if digest(grid) != grid_sha:
            raise ValueError(f"Changed original test grid in {sid}")
        ref = organizer_rttm(converter, directory, sid, grid)
        row = meeting("alimeeting-far", sid, path, wav_sha, ref, digest(ref))
        if not row["utterances"]:
            raise ValueError(f"No speaker intervals in original test grid {sid}")
        rows.append(row)
        annotations[sid] = dict(path=str(grid), grid_sha256=grid_sha, rttm=str(ref), rttm_sha256=digest(ref))
    manifest = directory / "meetings.jsonl"
    write_jsonl(manifest, rows)
    save(output, dict(split="test", sessions=len(rows), manifest_sha256=digest(manifest), recordings=waves,
                      annotations=annotations, original_test_sha256=digest(original), archive_sha256=release["archive_sha256"],
                      archive_crc64=release["archive_crc64"], archive_bytes=release["archive_bytes"],
                      converter_sha256=CONVERTER_SHA, converter_url=CONVERTER, means_receipt_sha256=digest(means)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("directory","means","output"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    prepare(a.directory, a.means, a.output)
