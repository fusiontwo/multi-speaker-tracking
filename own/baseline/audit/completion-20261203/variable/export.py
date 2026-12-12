"""Join measured pair lags to the exact released microphone and target inventory."""
import argparse
import gzip
import hashlib
import itertools
import json
import os
import sys
import time
from pathlib import Path
HERE=Path(__file__).resolve().parent
SRC=HERE.parents[1]/"spatex-ditd-followup"
sys.path.insert(0,str(SRC))
import summarize
from score import SETS, get_subset_path


def export(live):
    tmp=HERE/"scenes.pending.gz"
    n=0
    counts={}
    with gzip.open(tmp,"wt",encoding="utf8") as f:
        for subset in SETS:
            rows=summarize.raw_rows(subset,live=live)
            counts[subset]=len(rows)
            for uid,row in sorted(rows.items()):
                meta=(get_subset_path(subset)/"meta"/(uid+".json")).read_bytes()
                assert hashlib.sha256(meta).hexdigest()==row["inputs"][2]
                meta=json.loads(meta)
                nmic=meta["n_valid_mics"]
                assert nmic==row["mics"]==len(meta["mic_xyz"])
                source_index=None
                if "source_azimuths_deg" in meta:
                    assert meta["azim_deg"]==meta["source_azimuths_deg"][0]
                    source_index=0
                else:
                    assert subset==SETS[0]
                pairs=list(itertools.combinations(range(nmic),2))
                summary=summarize.row_scores(row)
                assert len(pairs)==summary["pairs"]
                ref=[125*v for v in row["ref"]["lag"]]
                pred=[125*v for v in row["pred"]["lag"]]
                err=[abs(a-b) for a,b in zip(ref,pred,strict=True)]
                assert sum(err)/len(err)==summary["ditd_us"]
                # The release scorer uses each valid upper-triangle pair once.
                total=500 if subset==SETS[0] else 1000
                sample=dict(subset=subset,scene_id=uid,valid_mics=nmic,geometry_m=meta["mic_xyz"],
                      valid_channel_mask=[1]*nmic,target_source_index=source_index,target_wave_sha256=row["inputs"][1],
                      target_azim_deg=meta["azim_deg"],enhanced_sha256=row["output_sha256"],
                      pairs=pairs,reference_itd_us=ref,estimated_itd_us=pred,absolute_error_us=err,
                      release_ref_itd_us=[125*v for v in row["ref"]["native_lag"]],
                      release_estimated_itd_us=[125*v for v in row["pred"]["native_lag"]],
                      within_scene_weight=1/len(pairs),scene_weight_in_registered_aggregate=1/total,
                      subset_scene_weight=1/500,scene_mean_us=summary["ditd_us"])
                f.write(json.dumps(sample,separators=(",",":"))+"\n")
                n+=1
    if not live:
        assert n==1500 and all(x==500 for x in counts.values())
    name="scenes-partial.jsonl.gz" if live else "scenes-full.jsonl.gz"
    os.replace(tmp,HERE/name)
    print(counts,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--follow",action="store_true")
    args=p.parse_args()
    if args.follow:
        while not (SRC/"SHA256SUMS").is_file():
            time.sleep(45)
    export(live=not args.follow)
