"""Check original RAMC partition membership, speaker overlap and the effect of its unregistered event label."""
import argparse
from collections import Counter, defaultdict
import gzip
from itertools import combinations
import json
from pathlib import Path
import tempfile

from evaluation.io import digest
from experiments.beyond_der_ami_analysis import nist_score


def inspect(root, archive, inference, output):
    identity = json.loads(archive.read_text())
    files = identity["files"]
    data = root / "metadata/MDT2021S003"
    recipe = root / "publisher_recipe"
    metadata = data / "SPKINFO.txt"
    if digest(metadata) != files["MDT2021S003/SPKINFO.txt"]["sha256"] or not identity["gzip_crc_verified"]:
        raise ValueError("Invalid publisher speaker inventory")
    people = {line.split("\t")[1] for line in metadata.read_text().splitlines()[1:]}
    rosters, references, shared, events = {}, {}, {}, Counter()
    for partition in ("train", "dev", "test"):
        folder = root / "metadata/DataPartition"
        path = folder / (partition + ".tsv")
        if digest(path) != files["DataPartition/" + path.name]["sha256"]:
            raise ValueError("Archive partition file changed")
        lines = path.read_text().splitlines()
        if lines[0] != "../MDT2021S003/WAV/":
            raise ValueError("Unknown file schema")
        partition_ids = {Path(line.split()[0]).stem for line in lines[1:]}
        rows = defaultdict(list)
        participants = set()
        for line in (recipe / ("rttm_gt_" + partition)).read_text().splitlines(keepends=True):
            sid, speaker = line.split()[1], line.split()[7]
            if speaker in people:
                participants.add(speaker)
            elif speaker != "G00000000":
                raise ValueError("Unexpected speaker outside the publisher registry")
            rows[sid].append(line)
        github_ids = [Path(line).stem for line in (recipe / (partition + ".tsv")).read_text().splitlines()]
        if partition_ids != set(rows) or set(github_ids) != partition_ids or len(lines)-1 != len(github_ids) or len(github_ids) != len(partition_ids):
            raise ValueError("Archive, Git roster and reference IDs differ")
        if any(len({l.split()[7] for l in r} & people) != 2 for r in rows.values()):
            raise ValueError("Expected two registered speakers in each recording")
        shared[partition] = participants
        rosters[partition] = dict(recordings=len(rows), registered_speakers=len(participants),
            registry_overlap_with_event_id="G00000000" in people, archive_partition_sha256=digest(path),
            github_tsv_sha256=digest(recipe / (partition + ".tsv")), rttm_sha256=digest(recipe / ("rttm_gt_" + partition)))
        if partition == "test":
            references = rows
            for sid in rows:
                txt = data / "TXT" / (sid + ".txt")
                if digest(txt) != files["MDT2021S003/TXT/" + txt.name]["sha256"]:
                    raise ValueError("Annotation changed")
                for line in txt.read_text().splitlines():
                    fields = line.split("\t")
                    if fields[1] == "G00000000":
                        events[fields[3].strip()] += 1
    first = json.loads((inference / "nist_native.json").read_text())
    raw = inference / "predictions.jsonl"
    if (digest(raw) != first["source_sha256"] or set(first["sessions"]) != set(references)
            or first["scorer_sha256"] != digest("vendor/dscore/scorelib/md-eval-22.pl")):
        raise ValueError("Different original predictions or scorer")
    test = {r["session"]: r for r in map(json.loads, (root / "test_transport/paper_test/test_manifest.jsonl").open())}
    scored = {}
    log = output.with_suffix(".log.gz")
    with tempfile.TemporaryDirectory() as tmp, gzip.open(log, "wt") as audit, raw.open() as stream:
        tmp = Path(tmp)
        for pred in map(json.loads, stream):
            sid = pred["session"]
            if sid in scored or pred["dataset"] != "magicdata-ramc":
                raise ValueError("Duplicated or wrong recording")
            uem = tmp / "test.uem"
            uem.write_text("".join(f"{sid} 1 {a:.9f} {b:.9f}\n" for a,b in test[sid]["uem"]))
            ref = tmp / "reference.rttm"
            ref.write_text("".join(line for line in references[sid] if line.split()[7] in people))
            audit.write(sid+"\n")
            scored[sid] = nist_score(sid, pred, ref, uem, tmp, log=audit)
    if set(scored) != set(references):
        raise ValueError("Incomplete participant-only rescoring")
    pooled = {}
    for key, scores in (("publisher_all_tracks", first["sessions"]), ("registered_participants_only", scored)):
        totals = {k:sum(r[k] for r in scores.values()) for k in next(iter(scored.values()))}
        totals["DER_percent"] = 100*sum(totals[k] for k in ("miss_seconds","false_alarm_seconds","confusion_seconds"))/totals["reference_speaker_seconds"]
        pooled[key] = totals
    return dict(archive_sha256=identity["archive_sha256"], speaker_registry_sha256=digest(metadata),
                scorer_sha256=first["scorer_sha256"], predictions_sha256=first["source_sha256"],
                original_nist_sha256=digest(inference / "nist_native.json"), participant_nist_log_sha256=digest(log),
                partitions=rosters, speakers_in_both={a+"_"+b:len(shared[a]&shared[b]) for a,b in combinations(shared,2)},
                test_event_labels=dict(events), pooled=pooled, participant_only_sessions=scored,
                scope="Fixed full predictions, UEM, overlap and zero collar. Removing the unregistered event track only from the scoring reference is a diagnostic. Primary scores retain the publisher RTTM.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root","archive","inference","output"):
        p.add_argument(name,type=Path)
    a = p.parse_args()
    if a.output.exists() or a.output.with_suffix(".log.gz").exists():
        raise FileExistsError(a.output)
    report = inspect(a.root,a.archive,a.inference,a.output)
    a.output.write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps({key:report[key] for key in ("speakers_in_both","test_event_labels","pooled")}))
