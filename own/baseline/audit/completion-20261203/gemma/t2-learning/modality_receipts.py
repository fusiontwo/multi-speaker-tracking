"""Verify saved Gemma decoder observations without loading the model or repeating generation."""
import hashlib
import json
import os
from pathlib import Path
import tempfile

HERE = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def speaker_overlap(endpoint):
    data = Path(endpoint["checkpoint"]).parents[2]/"data"
    gemma = HERE.parent
    pilot = read(gemma/"g3-roster.json")
    pilot_train = {uid for stage in pilot["stages"] for uid,_ in stage["examples"]}
    pilot_test = {uid for task in pilot["heldout"].values() for uid,_ in task}
    manifests = {}
    scenes = {}
    for split in ("train","test"):
        source = data/f"specs-{split}.jsonl"
        hasher = hashlib.sha256()
        with source.open("rb") as stream:
            for line in stream:
                hasher.update(line)
                row = json.loads(line)
                if row["id"] in pilot_train | pilot_test:
                    assert row["id"] not in scenes
                    scenes[row["id"]] = row
        manifests[split] = hasher.hexdigest()
    assert scenes.keys() == pilot_train | pilot_test
    assert pilot["plan_sha256"] == sha(gemma/"g3-plan.json")
    assert endpoint["parent"] == read(gemma/"kv/g3-training.json")["sha256"]
    cohorts = {"G3_train":[scenes[uid] for uid in sorted(pilot_train)],
               "G3_heldout":[scenes[uid] for uid in sorted(pilot_test)]}
    for stage, folder in (("T2",HERE),("diversity",HERE/"diversity")):
        roster = read(folder/"roster.json")
        assert roster["parent"] == endpoint["parent"]
        for split, rows in roster["splits"].items():
            cohorts[stage+"_"+split] = [r["scene"] for r in rows]
    members = {}
    for name, rows in cohorts.items():
        sources = [s for row in rows for s in row["sources"] if not s["dropped"]]
        members[name] = dict(scenes={r["id"] for r in rows},speakers={str(s["spk"]) for s in sources},
                             utterances={s["utt"] for s in sources},
                             microphone_coordinates={hashlib.sha256(json.dumps(r["mics_rel"],separators=(",",":")).encode()).hexdigest()
                                                     for r in rows})
    import itertools
    overlaps = {}
    for a,b in itertools.combinations(members,2):
        overlaps[a+"/"+b] = {k:sorted(ids & members[b][k]) for k,ids in members[a].items()}
    return dict(pilot_roster_sha256=sha(gemma/"g3-roster.json"), source_manifests_sha256=manifests,
                matched_roster_sha256=sha(HERE/"roster.json"), diversity_roster_sha256=sha(HERE/"diversity/roster.json"),
                counts={s:{k:len(v) for k,v in group.items()} for s,group in members.items()},
                overlaps=overlaps, speaker_basis="All non-dropped source speakers in the saved scene specification")


def inspect():
    endpoint = read(HERE / "result.json")
    work = Path(endpoint["checkpoint"]).parent
    runtime = HERE.parent / "kv/pilot-code"
    inputs = [sha(HERE / "modality-registration.md"), sha(HERE / "modality.py"), endpoint["sha256"],
              sha(runtime / "sharing.py"), sha(runtime / "pllm_gemma3n.py"), sha(HERE / "learn.py"),
              sha(HERE / "upstream.json")]
    binding = hashlib.sha256(repr(inputs).encode()).hexdigest()
    validation = {r["id"]: r for r in endpoint["endpoint"]["val"]["pairs"]}
    origins = {}
    modes = {}
    for arm in ("identity", "crossed", "spatial-only"):
        pairs = {}
        for uid, original in sorted(validation.items()):
            observation = work / "modality-observations" / f"{uid}-{arm}.json"
            if not observation.exists():
                continue
            hook = read(observation)
            assert hook["binding"] == binding
            origins[str(observation.relative_to(work))] = sha(observation)
            signatures = {key: sorted({r[key] for r in hook["observations"]})
                          for key in ("original_audio", "actual_audio", "rest", "space")}
            assert len(signatures["rest"]) == len(signatures["actual_audio"]) == len(signatures["original_audio"]) == 1
            assert (signatures["actual_audio"] == signatures["original_audio"]) == (arm != "spatial-only")
            records = {}
            for orientation in ("native", "rotated"):
                for space in ("physical", "zero"):
                    path = work / ("modality-" + arm) / f"{uid}-{orientation}-{space}.json"
                    if not path.exists():
                        continue
                    row = read(path)
                    assert (row["fingerprint"], row["id"], row["condition"], row["intervention"]) == (
                        binding, uid, orientation, space)
                    ref = original["outputs"][orientation + "_" + space]
                    assert row["expected"] == ref["expected"] and row["projected_sha256"] == ref["projected_sha256"]
                    if arm == "identity":
                        assert all(row[k] == ref[k] for k in ("yes_logit", "no_logit", "greedy_token_id"))
                    origins[str(path.relative_to(work))] = sha(path)
                    records[orientation + "_" + space] = dict(
                        expected=row["expected"], first=row["first"], margin=row["yes_logit"]-row["no_logit"])
            pair = dict(records=records, decoder_hashes=signatures)
            if len(records) == 4:
                physical = [records[k + "_physical"] for k in ("native", "rotated")]
                margins = {r["expected"]: r["margin"] for r in physical}
                assert set(margins) == {"yes", "no"} and len(signatures["space"]) == 3
                za, zb = (records[k + "_zero"] for k in ("native", "rotated"))
                assert (za["first"], za["margin"]) == (zb["first"], zb["margin"])
                pair.update(half_difference=(margins["yes"]-margins["no"])/2,
                            common_margin=(margins["yes"]+margins["no"])/2,
                            paired_choice=all(r["first"] == r["expected"] for r in physical),
                            paired_rank=margins["yes"] > 0 > margins["no"])
            pairs[uid] = pair
        modes[arm] = pairs
    ids = sorted(validation)
    verified_acoustic_sources = []
    for i, uid in enumerate(ids):
        donor = ids[(i+1) % len(ids)]
        crossed = modes["crossed"].get(uid)
        zeroed = modes["spatial-only"].get(uid)
        source = modes["spatial-only"].get(donor)
        if crossed and source:
            assert crossed["decoder_hashes"]["actual_audio"] == source["decoder_hashes"]["original_audio"]
            verified_acoustic_sources.append([uid, donor])
        if crossed and zeroed:
            assert crossed["decoder_hashes"]["actual_audio"] != zeroed["decoder_hashes"]["original_audio"]
            assert crossed["decoder_hashes"]["rest"] == zeroed["decoder_hashes"]["rest"]
            if len(zeroed["records"]) == 4:
                assert crossed["decoder_hashes"]["space"] == zeroed["decoder_hashes"]["space"]
    return dict(binding=binding, checkpoint_sha256_from_training_receipt=endpoint["sha256"],
                validation_ids=ids, modes=modes, verified_crossed_acoustic_sources=verified_acoustic_sources,
                roster_overlap=speaker_overlap(endpoint), saved_source_sha256=origins, complete_modality_report=(HERE / "modality.json").is_file(),
                official_SFT_cells=0)


if __name__ == "__main__":
    result = inspect()
    with tempfile.NamedTemporaryFile(mode="w", dir=HERE, delete=False) as out:
        json.dump(result, out, indent=1, allow_nan=False)
        out.write("\n")
        out.flush()
        os.fsync(out.fileno())
    os.replace(out.name, HERE / "modality-partial.json")
