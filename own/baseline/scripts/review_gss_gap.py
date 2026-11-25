"""Audit the three seven-channel extraction timelines and the frozen cpWER bound in each LibriCSS stratum."""
import argparse
from collections import Counter, defaultdict
from decimal import Decimal, ROUND_CEILING
import json
from pathlib import Path

import soundfile as sf

from common.file_hash import sha256_file


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    audit=Path("results/audit_16/confirm_20261125")
    files=[audit/n for n in ("clean_gss.json","gss_reassignment_verified.json","spatial_der.json")]
    score,bounds,diar=[json.loads(p.read_text()) for p in files]
    sessions={r["session"]:r for r in score["sessions"]}
    roster=set(json.loads(Path("configs/libricss_test_roster.json").read_text())["sessions"])
    if any(set(x)!=roster for x in (sessions,bounds["meetings"],diar["meetings"])):
        raise ValueError("Incomplete data across GSS, assignment bounds and diarization")
    groups=defaultdict(Counter)
    receipts={}
    for sid,r in sessions.items():
        all_keys=[]
        ids=[]
        identities=[]
        for root in ("repro16_gss_corpus","audit16_switching","audit16_switching_tf"):
            directory=Path(".runtime")/root/sid
            receipt=directory/"receipt.json"
            arm=json.loads(receipt.read_text())
            identities.append((arm["audio_sha256"],arm["mask_sha256"]))
            keys=[]
            for s in arm["segments"]:
                p=directory/s["file"]
                info=sf.info(p)
                if info.samplerate!=16000 or info.channels!=1 or sha256_file(p)!=s["sha256"]:
                    raise ValueError(f"Changed segment {p}")
                keys.append((s["speaker"],round(s["start"]*16000),info.frames))
            if len(set(keys))!=len(keys):
                raise ValueError("Ambiguous time key")
            all_keys.append(set(keys))
            ids.append(sha256_file(receipt))
        if len(set(identities))!=1 or all_keys[0]!=all_keys[1] or len(all_keys[0])!=r["segments"]:
            raise ValueError("Changed time-only controls")
        bound=bounds["meetings"][sid]
        if r["words"]!=bound["words"] or not 0<=bound["lower"]<=bound["upper"]<=r["errors"]:
            raise ValueError("Unmatched reassignment result")
        dr=diar["meetings"][sid]
        counts=Counter(recordings=1,words=r["words"],errors=r["errors"],lower=bound["lower"],upper=bound["upper"],
                       time_segments=len(all_keys[0]),tf_segments=len(all_keys[2]),
                       shared_speaker_start_length=len(all_keys[0]&all_keys[2]),changed_recordings=int(all_keys[0]!=all_keys[2]),
                       refined_der_error_s=dr["refined"]["errors"],ref_speaker_s=dr["refined"]["ref"])
        groups[dr["condition"]].update(counts)
        groups["all"].update(counts)
        receipts[sid]=ids
    for g in groups.values():
        g["cpWER"]=100*g["errors"]/g["words"]
        g["refined_DER"]=100*g["refined_der_error_s"]/g["ref_speaker_s"]
        g["fixed_segments_best_cpWER_lower"]=100*g["lower"]/g["words"]
    total=groups["all"]
    # At two displayed decimals the upper endpoint rounds to the next number.
    max_paper_errors=int((Decimal("0.06535")*total["words"]).to_integral_value(rounding=ROUND_CEILING))-1
    result=dict(groups=groups, target_displayed_percent="6.53",maximum_errors_rounding_to_target=max_paper_errors,
                minimum_error_reduction_beyond_segment_reassignment=total["lower"]-max_paper_errors,
                scope="cpWER bound applies only to the original fixed words and segments. TF timeline differences are descriptive.",
                inputs={str(p):sha256_file(p) for p in files}, receipt_order=["time segment","time switching","estimated-TF switching"],
                receipt_hashes=receipts)
    with args.output.open("x") as f:
        json.dump(result,f,indent=2)
    print(dict(total),max_paper_errors)


if __name__=="__main__":
    main()
