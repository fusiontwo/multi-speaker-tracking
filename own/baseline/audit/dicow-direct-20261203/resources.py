"""Read archived official logs/outputs and size the direct foreground run without using a GPU."""
import csv
from datetime import datetime
import json
from pathlib import Path
import shutil
from zoneinfo import ZoneInfo

import direct as d

EVIDENCE = d.BASE / "evidence/inputs"
OUTPUTS = d.ROOT / "outputs"
KST = ZoneInfo("Asia/Seoul")


def read(path):
    return json.loads(path.read_bytes())


def workload(cuts):
    items = seconds = 0
    for c in cuts:
        ts = d.tracks(c)
        n = len({s["speaker"] for t in ts for s in t["cut"]["supervisions"]})
        items += n
        seconds += n * max(t["cut"]["duration"] + t["offset"] for t in ts)
    return dict(items=items, speaker_seconds=seconds)


def decode_control(side, split, mode, sample):
    run = f"dicow-{split}-{mode}-ctc-native"
    path = EVIDENCE / f"dicow-official-tree-condition-{side}-{run}.json"
    r = read(path)
    attempt = Path(r["official_attempt"])
    pairs = d.ids(d.read_cuts(r["manifest"]))
    result = d.score(attempt / "decode.log", attempt / "decode", pairs)
    d.require(result["table_sha256"] == r["official_all_session_wer_sha256"], str(path))
    timed_vram = [m for t, m in sample if r["started_unix"] <= t <= r["finished_unix"]]
    return dict(record=str(path.relative_to(d.BASE)), record_sha256=d.sha(path),
                wall_s=r["finished_unix"]-r["started_unix"], trainer_s=result["trainer_seconds"],
                items=workload(d.read_cuts(r["diarization_manifest"] or r["manifest"]))["items"],
                sessions=len(pairs), footprint=d.footprint(attempt),
                sampled_board_mib_max=max(timed_vram, default=None), board_samples=len(timed_vram))


def driver_control(side, split):
    path = EVIDENCE / ("dicow-official-diarizen-driver" + ("-b" if side == "b" else "") + f"-dicow-{split}-diar-direct-ctc-native.json")
    r = read(path)
    attempt = Path(r["attempt"])
    d.require(r["passed"] and d.sha(r["diar_manifest"]) == r["diar_manifest_sha256"], str(path))
    return dict(record=str(path.relative_to(d.BASE)), record_sha256=d.sha(path),
                wall_s_second_precision=datetime.fromisoformat(r["finished"]).replace(tzinfo=KST).timestamp()-r["started_unix"],
                sessions=r["recordings"], footprint=d.footprint(attempt), driver_log_bytes=(attempt / "driver.log").stat().st_size,
                rttm_bytes=sum(p.stat().st_size for p in (attempt / "rttm").glob("*.rttm")))


def main():
    sampler = d.ROOT / "logs/resource-sampler-20261129.csv"
    with sampler.open() as stream:
        sample = [(datetime.fromisoformat(row["time"]).replace(tzinfo=KST).timestamp(), int(row["vram_used_mib"]))
                  for row in csv.DictReader(stream) if row["vram_used_mib"].isdigit()]
    pilot = OUTPUTS / "dicow-official-tree-torch270-nsf-oracle/attempt-001"
    cuts = d.read_cuts(pilot / "reference.jsonl.gz")
    result = d.score(pilot / "decode.log", pilot / "decode", d.ids(cuts))
    pilot_dir = next((pilot / "decode").rglob("wer")) / d.ids(cuts)[0][1]
    report = dict(measured_at=datetime.now(KST).isoformat(), disk_free_bytes=shutil.disk_usage(OUTPUTS).free,
                  shm_free_bytes=shutil.disk_usage("/dev/shm").free, sampler=str(sampler), nsf_pilot=dict(path=str(pilot),
                  trainer_s=result["trainer_seconds"], log_sha256=result["log_sha256"], table_sha256=result["table_sha256"],
                  footprint=d.footprint(pilot), per_session=d.footprint(pilot_dir),
                  **workload(cuts)), measured={}, estimates={})
    rate = result["trainer_seconds"] / workload(cuts)["speaker_seconds"]
    # Average per-session WER files from 12 real NSF outputs, excluding historical checkpoints.
    session_dirs = []
    for receipt in sorted((OUTPUTS / "dicow-nsf-oracle-ctc-native").glob("group-*/attempt-*/completed.json")):
        table = receipt.parent / read(receipt)["report"]
        session_dirs.extend((table.parent / "wer").iterdir())
    session_bytes = sum(d.footprint(p)["allocated_bytes"] for p in session_dirs)
    report["nsf_historical_wer_only"] = dict(sessions=len(session_dirs), allocated_bytes=session_bytes)
    nsf, _, _ = d.roster("nsf")
    for mode in ("oracle", "diar"):
        path = nsf if mode == "oracle" else d.ROOT / "data/manifests-diar/predicted/nsf.jsonl.gz"
        work = workload(d.read_cuts(path))
        report["estimates"][f"nsf/{mode}"] = dict(**work, proxy=str(path), decode_s_per_side=rate*work["speaker_seconds"],
            retained_decode_bytes_per_side=round(session_bytes * 160 / len(session_dirs)
            + d.footprint(pilot)["allocated_bytes"] - d.footprint(pilot_dir)["allocated_bytes"]))
    noisy_items = workload(d.read_cuts(d.ROOT / "data/manifests-diar/predicted/libri3-both.jsonl.gz"))["items"]
    for side in ("a", "b"):
        archive = OUTPUTS / ("diarizen-b32-nsf" if side == "a" else "diarizen-independent-b32-nsf")
        rows = read(archive / "recordings.json")
        d.require(len(rows) == 160 and all(r["device"] == "cuda" for r in rows), str(archive))
        nsf_driver_s = sum(r["seconds"] for r in rows)
        report["measured"][side] = m = dict(nsf_batch32_other_runner=dict(path=str(archive), recordings=len(rows),
                  recordings_sha256=d.sha(archive / "recordings.json"),
                  inference_s=nsf_driver_s, footprint=d.footprint(archive)))
        for split in ("libri3-clean", "libri2-both"):
            for mode in ("oracle", "diar-direct"):
                m[f"{split}/{mode}"] = decode_control(side, split, mode, sample)
            m[f"{split}/driver"] = driver_control(side, split)
        report["estimates"][side] = e = {}
        for mode in ("oracle", "diar-direct"):
            control = m[f"libri3-clean/{mode}"]
            items = 9000 if mode == "oracle" else noisy_items
            e[f"libri3-both/{mode}"] = dict(items=items, decode_s=control["wall_s"]*items/control["items"],
                                              retained_bytes=control["footprint"]["allocated_bytes"])
        e["libri3-both/driver"] = dict(seconds=m["libri2-both/driver"]["wall_s_second_precision"],
                                       retained_bytes=m["libri3-clean/driver"]["footprint"]["allocated_bytes"])
        # Mask + observed RTTMs plus driver log sized by the short-mixture driver per cut.
        mask = d.ROOT / "data/manifests-diar/predicted/nsf.jsonl.gz"
        nsf_log_bytes = round(160/3000 * m["libri3-clean/driver"]["driver_log_bytes"])
        e["nsf/driver"] = dict(seconds=nsf_driver_s, retained_bytes=m["nsf_batch32_other_runner"]["footprint"]["allocated_bytes"]
                               + mask.stat().st_size + nsf_log_bytes)
        nsf_estimates = [report["estimates"][f"nsf/{mode}"] for mode in ("oracle", "diar")]
        libri_decodes = [e[f"libri3-both/{mode}"] for mode in ("oracle", "diar-direct")]
        drivers = [e["nsf/driver"], e["libri3-both/driver"]]
        seconds = (sum(r["decode_s_per_side"] for r in nsf_estimates)
                   + sum(r["decode_s"] for r in libri_decodes) + sum(r["seconds"] for r in drivers))
        allocated = (sum(r["retained_decode_bytes_per_side"] for r in nsf_estimates)
                     + sum(r["retained_bytes"] for r in libri_decodes + drivers))
        e["all_four_serial_hours"] = seconds/3600
        e["all_four_retained_mib"] = allocated/2**20
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
