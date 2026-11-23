"""Fix all prior beam timestamps, model counterfactual windows and source-purged evaluation before scoring."""

from collections import Counter, defaultdict
from pathlib import Path
import pandas as pd
import soundfile as sf
import json
from auxlib import (
    BASE,
    FS,
    MANIFEST,
    MCA,
    MODES,
    OLD_CACHE,
    OUT,
    PREV,
    SEED,
    SPATIAL,
    STEMS,
    TMP,
    cid,
    digest,
    manifests,
    read,
    save,
    split_of,
    stable,
)


def main():

    OUT.mkdir(parents=True, exist_ok=True)
    TMP.mkdir(parents=True, exist_ok=True)
    rows = manifests()
    catalog = []
    sessions = {}
    ref_index = {r["session"]: r for r in map(json.loads, STEMS.open())}
    prior = PREV / "libricss_transfer"
    receipts = {r["session"]: r for r in read(prior / "blind_receipt.json")}
    front = {}
    for p in (BASE / "results/metrics/nsd_full_cohort").glob("*/*/frontend/metadata.json"):
        m = read(p)
        if (
            m.get("dataset") == "libricss"
            and m["conditioning"] == "estimated"
            and m["fbank_provenance"]["frame_shift_ms"] == 10
        ):
            front[m["session"]] = str(p.parent)
    source_lists = {}
    source_visits = defaultdict(Counter)
    for m in read(prior / "audio_only.json"):
        sid = m["session"]
        raw = rows["libricss", sid]
        par = int(m["parent"].split("session")[-1])
        split = split_of(par)
        p = prior / "blind" / (sid + ".csv.gz")
        assert digest(p) == receipts[sid]["blind"]
        d = pd.read_csv(p)
        d = d[(d.policy == "immediate") & (d.branch == 1)]
        slots = sorted(d.block.astype(int), key=lambda b: stable(cid(sid, b)))[:6]
        rec = sf.info(m["path"])
        stem = ref_index[sid]
        clean = sf.info(stem["audio_path"])
        assert rec.channels == 7 and clean.channels == 8 and rec.samplerate == clean.samplerate == FS
        assert (
            rec.frames - clean.frames == FS and len(set(stem["speaker_to_stem_channel"].values())) == 8
        )
        sessions[sid] = dict(
            dataset="libricss",
            raw=[m["path"]],
            raw_sha=[receipts[sid]["audio"]],
            stem=stem["audio_path"],
            parent=par,
            split=split,
            official=m["split"],
            condition=m["condition"],
            native_front=front.get(sid),
            raw_frames=rec.frames,
            ref_frames=clean.frames,
            stem_sha=digest(stem["audio_path"]),
            cache_env=str(OLD_CACHE / ("libri_" + sid + ".npz")),
            cache_sha=receipts[sid]["envelope"],
        )
        for q in d.itertuples():
            b = int(q.block)
            key = cid(sid, b)
            # A wider guard covers the full 4-second SpatialNet prefix. Audio elsewhere in transductive MCA enrollment
            # can still repeat. Only archive a split membership flag in the verifier-facing input.
            utt = {
                u["source_utterance_id"]
                for u in raw["utterances"]
                if u["start"] < b + 1.15 and u["end"] > b - 3.15
            }
            source_lists[key] = utt
            for u in utt:
                source_visits[u][split] += 1
            catalog.append(
                dict(
                    candidate=key,
                    dataset="libricss",
                    session=sid,
                    block=b,
                    split=split,
                    parent=par,
                    condition=m["condition"],
                    official=m["split"],
                    extra_models=b in slots,
                    initial_status="",
                )
            )
    # Assign reused source utterances to the partition containing the most query contexts. No outcome is consulted.
    own = {u: max(c, key=lambda s: (c[s], stable(u + s))) for u, c in source_visits.items()}
    for q in catalog:
        q["purged_keep"] = all(own[u] == q["split"] for u in source_lists[q["candidate"]])
    sets = {
        s: set().union(
            *(source_lists[q["candidate"]] for q in catalog if q["purged_keep"] and q["split"] == s)
        )
        for s in ["train", "dev", "test"]
    }
    assert not any(sets[a] & sets[b] for a, b in [("train", "dev"), ("train", "test"), ("dev", "test")])
    nmeta = {r["session"]: r for r in read(PREV / "audio_cohort.json")}
    n = pd.read_csv(PREV / "test_births.csv.gz").query(
        "cohort=='extension' and policy=='defer_combined' and branch==1 and first_status=='unresolved'"
    )
    assert len(n) == 95
    for a in n.itertuples():
        sid = a.session
        m = nmeta[sid]
        fr = read(PREV / "feature_receipts" / (sid + ".json"))
        sessions[sid] = dict(
            dataset="notsofar",
            raw=m["files"],
            raw_sha=fr["inputs"],
            parent=sid,
            split="transfer",
            official="test",
            condition=m["room"],
            cache_env=str(OLD_CACHE / (sid + ".npz")),
            cache_sha=fr["cache_sha256"],
        )
        catalog.append(
            dict(
                candidate=cid(sid, a.block),
                dataset="notsofar",
                session=sid,
                block=int(a.block),
                split="transfer",
                parent=sid,
                condition=m["room"],
                official="test",
                extra_models=False,
                initial_status="UNVERIFIABLE",
                purged_keep=True,
            )
        )
    t = pd.DataFrame(catalog).sort_values(["dataset", "session", "block"])
    assert t.candidate.is_unique and sum((t.dataset == "libricss") & (t.official == "test")) == 1656
    t.to_csv(OUT / "anchors.csv", index=False)
    save(OUT / "recordings.json", sessions)
    verified = sum(
        Path(v["cache_env"]).exists() and digest(v["cache_env"]) == v["cache_sha"]
        for v in sessions.values()
    )
    for m in sessions.values():
        assert all(digest(p) == h for p, h in zip(m["raw"], m["raw_sha"]))
    save(
        OUT / "design.json",
        dict(
            seed=SEED,
            policies=MODES,
            primary="Original beam candidates, source-purged train/dev/test; model-produced pairs as transfer at the same selected timestamps.",
            fixed_false_acceptance=0.10,
            additional_reported_far=[0.05, 0.20],
            operating_point="largest dev recall with empirical FAR <= 0.10. Matched-FAR test curve is analysis-only. Four parent-cluster resampling and leave-one-parent-out.",
            inputs=dict(
                prior_commit="1f34d19df",
                anchor_sha=digest(OUT / "anchors.csv"),
                manifest_sha=digest(MANIFEST),
                mapping_sha=digest(STEMS),
                SpatialNet=digest(SPATIAL),
                MCA_local=digest(MCA),
                available_verified_caches=verified,
                sessions=len(sessions),
            ),
            source_split=dict(
                groups={"train": [0, 1, 2, 3], "dev": [4, 5], "test": [6, 7, 8, 9]},
                disjoint_clip_sources={k: len(v) for k, v in sets.items()},
                shared_retained_source_ids=0,
                rule="Dominant number of candidate contexts per source ID; hash breaks ties. Retain only queries owned by that partition throughout -3.15/+1.15 s. Speaker identities may repeat.",
            ),
            primary_candidates=t[t.dataset == "libricss"].groupby("split").size().to_dict(),
            retained=t[(t.dataset == "libricss") & t.purged_keep].groupby("split").size().to_dict(),
            model_pairs_per_backend=int(t.extra_models.sum()),
            notsofar_unknowns=95,
            source_exposure="All official recordings previously analyzed. Internal research partition is a pilot.",
        ),
    )
    print(read(OUT / "design.json")["retained"])


if __name__ == "__main__":
    main()
