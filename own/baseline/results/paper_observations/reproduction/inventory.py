"""Check original census intervals against the stored 90,922 stable turn keys."""

import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from common import MAN, MET, OLD, lines, read, save, sha
from activity import score
from experiments.reanalysis.census import CENSUS, QUAL
from experiments.reanalysis.observations import descriptors
from evaluation.io import load_audio


def main():
    sessions = lines(MAN)
    old = (
        pd.read_csv(OLD / "utterances.csv.gz")
        .set_index(["dataset", "session", "utterance_id"])
        .sort_index()
    )
    cache = {}
    ledger = []
    census = []
    wave = []
    windows = []
    roster = []
    disclosure = []
    for s in sessions:
        ds = s["dataset"]
        sid = s["session"]
        partition = s["split"]
        disclosure.append(
            dict(
                dataset=ds,
                session=sid,
                group=s["leakage_group"],
                split=partition,
                recordings=len(s["recordings"]),
                turns=len(s["utterances"]),
                uem=bool(s.get("uem")),
            )
        )
        if ds == "wolf":
            rec = next(r for r in s["recordings"] if "derived_view_of" in r)
            for off in range(0, rec["frames"] - 48000 + 1, 48000 * 60):
                x, sr = load_audio(rec, off / 48000, off / 48000 + 1)
                assert sr == 48000 and x.shape == (48000, 8)
                windows.append(
                    dict(
                        session=sid,
                        start_sample=off,
                        end_sample=off + 48000,
                        sample_rate=sr,
                        channel_paths=json.dumps(rec["audio_paths"]),
                        float32_sha256=hashlib.sha256(x.astype("<f4", copy=False).tobytes()).hexdigest(),
                    )
                )
                for row in descriptors(x):
                    wave.append(dict(session=sid, start_sample=off, **row))
        if ds == "mcorec" and partition == "test":
            p = MET / "mcorec_roster/predictions" / (sid + ".json")
            rec = read(p)
            roster.append(
                dict(session=sid, predicted=rec["profiles"]["baseline"]["first_stop"], file=str(p))
            )
        if not s["utterances"] or not s.get("uem"):
            continue
        receipt = read(CENSUS / ds / partition / sid / "complete.json")
        p = Path(receipt["source"])
        count = receipt["first_stop"]
        if ds == "notsofar" and partition in ("test", "dev"):
            p = QUAL / partition / sid / "posterior.npz"
            with np.load(p) as v:
                count = int(v["count"])
                signal = v["probs"][:, :count] > read(QUAL / "inference_profile.json")["activity_threshold"]
                end = float(v["length"])
            pred = []
            for i in range(count):
                v = np.diff(np.pad(signal[:, i].astype(int), 1))
                pred.extend(
                    dict(start=min(end, 0.01 * a), end=min(end, 0.01 * b), speaker=f"spk{i}")
                    for a, b in zip(np.flatnonzero(v == 1), np.flatnonzero(v == -1))
                )
        elif p.suffix == ".jsonl":
            if p not in cache:
                cache[p] = {k["session"]: k for k in lines(p)}
            pred = cache[p][sid]["segments"]
        else:
            v = read(p)
            pred = v.get("baseline", v)["segments"]
        turns, sp, _ = score(s, pred, "Beyond DER local", p)
        a = pd.DataFrame(turns)
        g = old.loc[(ds, sid)].loc[a.utterance_id]
        assert np.max(abs(a.coverage.to_numpy() - g.prediction.to_numpy())) < 1e-8
        census.extend(
            a[
                [
                    "dataset",
                    "group",
                    "session",
                    "speaker",
                    "utterance_id",
                    "duration",
                    "coverage",
                    "peak",
                    "overlap",
                    "stage",
                ]
            ].to_dict("records")
        )
        ledger.append(
            dict(
                dataset=ds,
                session=sid,
                split=partition,
                group=s["leakage_group"],
                rows=len(turns),
                speakers=len(sp),
                predicted_count=count,
                reference_count=len(sp),
                source=str(p),
                source_sha256=sha(p),
                annotation_sha=s.get("annotation_sha256"),
            )
        )
    assert len(census) == len(old) == 90922
    save(pd.DataFrame(census), "00_inventory/recounted_turns.csv.gz")
    save(pd.DataFrame(ledger), "00_inventory/census_sources.csv")
    save(pd.DataFrame(disclosure), "00_inventory/sessions.csv")
    save(pd.DataFrame(wave), "03_spatial_effectiveness/wolf_measured_pairs.csv.gz")
    rs = pd.DataFrame(lines(MET / "mcorec_roster/target_rosters.jsonl")).query("split=='test'")
    save(
        pd.DataFrame(roster).merge(rs[["session", "target_participants"]], validate="one_to_one"),
        "00_inventory/mcorec_rosters.csv",
    )
    from pathlib import Path as Pt

    save(pd.DataFrame(windows), "00_inventory/wolf_sample_ranges.csv")
    frozen = read(MET / "final_implementation_audit/checkpoints.json")["registered"]
    for item in frozen:
        p = Pt(item["checkpoint"])
        if p.is_dir():
            h = hashlib.sha256()
            for f in sorted(k for k in p.rglob("*") if k.is_file()):
                h.update(str(f.relative_to(p)).encode())
                h.update(f.read_bytes())
            sig = h.hexdigest()
        else:
            sig = sha(p)
        assert sig == item["sha256"]
    save(pd.DataFrame(frozen), "00_inventory/checkpoints.csv")
    save(
        pd.read_csv(MET / "final_implementation_audit/qualification.csv"),
        "00_inventory/qualified_scope.csv",
    )


if __name__ == "__main__":
    main()
