"""Check which native speaker minibatches depend on inter-recording order in seven official splits."""
from collections import Counter
import hashlib
import json

from dicow_runs import base, conditions, cuts, predicted_path, reference_path, root
from native_speaker_batches import cut_speakers, speaker_pairs
from verify_dicow_batch_order import trace


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def serialized_hash(values):
    raw = json.dumps(values, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


def compare_order(path, sessions):
    rows = cuts(path)
    by_id = {row["id"]: row for row in rows}
    assert len(rows) == len(by_id) == len(sessions) and by_id.keys() == set(sessions)
    published_order = [by_id[uid] for uid in sessions]
    native = speaker_pairs(rows)
    given = speaker_pairs(published_order)
    overlap = Counter(native) & Counter(given)
    counts = Counter(len(cut_speakers(row)) for row in rows)
    # With an even roster at every cut boundary, a sequential two-target loader
    # must always form the same ordered, within-recording pairs.
    invariant = all(n % 2 == 0 for n in counts)
    if invariant:
        assert len(native) == overlap.total() == len(given)
        assert all(len({uid for uid, _ in pair}) == 1 for pair in given)
    return dict(manifest_sha256=digest(path), cut_order_sha256=serialized_hash(list(by_id)),
                reference_order_sha256=serialized_hash(sessions), identical_cut_positions=sum(
                    a == b for a,b in zip(by_id,sessions,strict=True)),
                speaker_counts=dict(sorted(counts.items())), native_batches=len(native),
                unchanged_pairs_anywhere=overlap.total(), pairs_with_different_members=len(native)-overlap.total(),
                order_invariant_from_even_rosters=invariant,
                native_batch_sha256=serialized_hash(native), reference_order_batch_sha256=serialized_hash(given))


def main():
    lock = json.loads((base/"locks/dicow-emma-reference.json").read_bytes())
    index = {item["path"].split("/")[-1]:item for item in lock["files"]}
    results = {}
    for _,suffix,expected,_,_,stem in conditions:
        if suffix.startswith("lsmix-"):
            amount = suffix.split("-")[1]
            prefix = f"test-clean-{amount}mix-"
            name = f"librispeechmix_test-clean-{amount}mix.json"
        elif suffix.startswith("libri"):
            size,variant = suffix.split("-")
            prefix = variant + "_"
            name = f"{size}mix_{variant}.json"
        else:
            continue
        path = root/"docs/emma"/name
        assert digest(path) == index[name]["sha256"]
        public_ids = list(dict.fromkeys(row["session_id"] for row in json.loads(path.read_bytes())))
        assert len(public_ids) == expected and all(uid.startswith(prefix) for uid in public_ids)
        sessions = [uid.removeprefix(prefix) for uid in public_ids]
        results[suffix] = dict(
            sessions=expected, reference_sha256=digest(path),
            oracle=compare_order(reference_path(stem),sessions),
            estimated=compare_order(predicted_path(suffix),sessions))
        if results[suffix]["oracle"]["order_invariant_from_even_rosters"]:
            native = trace(reference_path(stem))
            assert serialized_hash(native) == results[suffix]["oracle"]["native_batch_sha256"]
            results[suffix]["oracle"]["release_dataset_getitem_batches"] = len(native)
    receipt = dict(official_reference_revision=lock["commit"], datasets=results,
                   scope="Compare batch membership under two file orders. Public reference file order does not establish the authors' decoder order.")
    dest = base/"evidence/inputs/dicow-mixture-pair-membership.json"
    dest.write_text(json.dumps(receipt,indent=2)+"\n")
    for suffix,row in results.items():
        print(suffix, [(k,row[k]["native_batches"],row[k]["pairs_with_different_members"],
                        row[k]["order_invariant_from_even_rosters"]) for k in ("oracle","estimated")])


if __name__ == "__main__":
    main()
