"""Measure completed Dixtral ASR groups from native decoder logs and validated raw-run receipts."""
import json
import re
import statistics

from dixtral_asr_runs import base,datasets,native_batches,native_group,root,roster,sha


def profile(key,role,protocol):
    spec=protocol["table_3"][datasets[key]]
    manifest=root/"data/manifests"/spec["manifest"]
    assert sha(manifest)==spec["cutset_sha256"]
    cuts=roster(manifest)
    ranges=native_batches(cuts,32 if key.startswith("lsmix") else 1)
    folder=root/"outputs"/f"dixtral-asr-{key}-{role}"
    groups=[]
    env="dixtral-gpu" if role=="primary" else "dixtral-independent"
    for start,end in ranges:
        completed=list((folder/f"group-{start:05d}").glob("attempt-*/completed.json"))
        if not completed:
            break
        receipt,=completed
        attempt=receipt.parent
        native=native_group(attempt,cuts[start:end],protocol["checkpoint_revision"],env)
        assert native==json.loads(receipt.read_bytes())
        log=attempt/"decode.log"
        runtime,=re.findall(r"'test_reference_runtime': ([\d.]+)",log.read_text(errors="replace"))
        config=attempt/"runtime.json"
        groups.append(dict(start=start,end=end,receipt_sha256=sha(receipt),runtime_sha256=sha(config),
                           decoder_seconds=float(runtime),runtime_receipt_to_completed_seconds=receipt.stat().st_mtime-config.stat().st_mtime,
                           prepare_to_runtime_receipt_seconds=config.stat().st_mtime-(attempt/"reference.jsonl.gz").stat().st_mtime))
    n=sum(row["end"]-row["start"] for row in groups)
    evaluated=sum(row["decoder_seconds"] for row in groups)
    wall=sum(row["runtime_receipt_to_completed_seconds"] for row in groups)
    assert len(groups)<=spec["groups"] and all(r["runtime_receipt_to_completed_seconds"]>0 for r in groups)
    complete_ranges={(g['start'],g['end']) for g in groups}
    leases=[]
    current=[]
    lease_log=folder/'gpu-lease.jsonl'
    if lease_log.exists():
        for line in lease_log.read_bytes().splitlines():
            entry=json.loads(line)
            if entry['groups_on_lease']==1:
                current=[]
            current.append(entry)
            if entry['released'] and all(e['returncode']==0 and (e['start'],e['end']) in complete_ranges for e in current):
                assert len(current)==entry['groups_on_lease']
                assert all(a['end']==b['start'] for a,b in zip(current,current[1:]))
                leases.append(dict(start=current[0]['start'],end=entry['end'],groups=len(current),
                                   wait_seconds=current[0]['wait_seconds'],elapsed_seconds=entry['elapsed_seconds']))
    return dict(full_recordings=len(cuts),full_groups=spec["groups"],completed_recordings=n,observed_groups=groups,
                decoder_seconds=evaluated,post_launch_seconds=wall,remaining_recordings=len(cuts)-n,
                completed_gpu_leases=leases,
                median_post_launch_seconds_per_group=statistics.median(r["runtime_receipt_to_completed_seconds"] for r in groups) if groups else None,
                extrapolated_remaining_post_launch_hours=(len(cuts)-n)*wall/n/3600 if n else None)


if __name__=="__main__":
    protocol=json.loads((base/"evidence/inputs/dixtral-asr-protocol.json").read_bytes())
    runs={f"{key}-{role}":profile(key,role,protocol) for key in ("lsmix-1","ami-sdm") for role in ("primary","independent")}
    output=base/"evidence/inputs/dixtral-asr-group-cost.json"
    output.write_text(json.dumps(dict(scope="Wall clock from per-group runtime receipt to validated completion includes decoder setup and scoring. Queue and unmeasured splits are excluded from the projection.",runs=runs),indent=2)+"\n")
    print({k:(v["completed_recordings"],v["median_post_launch_seconds_per_group"],v["extrapolated_remaining_post_launch_hours"]) for k,v in runs.items()})
