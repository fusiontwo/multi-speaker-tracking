"""Census of physical audio headers, session views and speaker-time annotations."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import soundfile as sf
from evaluation.datasets import ROOTS
from evaluation.intervals import activity_segments, by_speaker, duration


def census(manifest):
    groups = defaultdict(list)
    for line in Path(manifest).open():
        s = json.loads(line)
        groups[(s["dataset"], s["split"])].append(s)
    output = []
    for (ds, split), cohort in groups.items():
        active = Counter()
        speakers = Counter()
        insertions = returns = eligible = 0
        for s in cohort:
            if not s["utterances"] or not s["uem"]:
                continue
            eligible += 1
            intervals = by_speaker(s["utterances"], s["uem"])
            intervals = {k: v for k, v in intervals.items() if v}
            speakers[len(intervals)] += 1
            for a, b, ids in activity_segments(intervals, s["uem"]):
                active[len(ids)] += b - a
            # Operational labels describe activity in a recording, not a person entering the room.
            insertions += sum(
                v[0][0] >= s["uem"][0][0] + 30 for v in intervals.values()
            )
            returns += sum(
                b[0] - a[1] >= 30
                for turns in intervals.values()
                for a, b in zip(turns, turns[1:])
            )
        speech = sum(v for k, v in active.items() if k)
        output.append(
            dict(
                dataset=ds,
                split=split,
                sessions=len(cohort),
                session_hours=sum(
                    max(r["duration"] for r in s["recordings"]) for s in cohort
                )
                / 3600,
                recordings_by_channel_count=dict(
                    Counter(r["channels"] for s in cohort for r in s["recordings"])
                ),
                labeled_sessions=sum(bool(s["utterances"]) for s in cohort),
                scorable_uem_sessions=eligible,
                distribution_of_active_speaker_count=dict(speakers),
                seconds_by_concurrent_distinct_speakers=dict(active),
                overlap_fraction_of_speech=sum(v for k, v in active.items() if k >= 2)
                / speech
                if speech
                else None,
                first_onsets_after_30s=insertions if eligible else None,
                reappearances_after_30s=returns if eligible else None,
            )
        )
    return output


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    headers = {}
    for ds, root in ROOTS.items():
        counts = Counter()
        errors = []
        for path in Path(root).rglob("*"):
            if (
                path.suffix.lower() not in {".flac", ".wav", ".ogg", ".sph"}
                or not path.is_file()
            ):
                continue
            try:
                info = sf.info(path)
                counts[
                    f"{info.format}/{info.subtype}/{info.samplerate}Hz/{info.channels}ch"
                ] += 1
            except RuntimeError as e:
                errors.append(dict(file=str(path), error=str(e)))
        headers[ds] = dict(
            root=root, present=Path(root).is_dir(), counts=counts, errors=errors
        )
    own_data = Path(ROOTS["libricss"]).parent
    realman = own_data / "realman"
    status = realman / "download_status.json"
    other_entries = {
        "realman": {
            "local_audio_files": sum(
                p.is_file() and p.suffix.lower() in {".wav", ".flac", ".sph", ".ogg"}
                for p in realman.rglob("*")
            ),
            "files": sorted(p.name for p in realman.glob("*") if p.is_file()),
            "status": json.loads(status.read_text()) if status.is_file() else None,
        },
        "raw_and_processed": {
            "physical_files": sum(
                p.is_file()
                for name in ("raw", "processed")
                for p in (own_data / name).rglob("*")
            )
        },
        "manifests": "Local metadata directory",
    }
    args.out.write_text(
        json.dumps(
            dict(
                splits=census(args.manifest),
                physical_audio_headers=headers,
                other_entries_in_own_data=other_entries,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
