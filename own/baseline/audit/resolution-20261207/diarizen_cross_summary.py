"""Relate each historical recording's actual PCM to the observed output on a fixed installation."""
import hashlib
import json
from pathlib import Path

here=Path(__file__).resolve().parent
root=here.parents[1]
def read(path):
    return json.loads(path.read_bytes())

def overall(path):
    row,=[line for line in path.read_text().splitlines() if line.startswith("*** OVERALL ***")]
    return row.split()[3]

def main():
    inputs=read(here/"diarizen-pcm.json")
    rows={}
    for model in ("diarizen","diarizen-v2"):
        for index,side in enumerate(("A","B")):
            folder=here/"diarizen-cross"/model/side
            old=root/".artifacts/outputs"/(model+("-aishell4-sox" if index==0 else "-independent-aishell4"))
            historical_score=old/"dscore-precise.txt"
            if not historical_score.exists():
                historical_score=old/"dscore.txt"
            outcomes={}
            for uid in sorted(inputs[model]):
                receipt=read(folder/(uid+".json"))
                hyp=folder/(uid+".rttm")
                assert hashlib.sha256(hyp.read_bytes()).hexdigest()==receipt["output_sha256"]
                reference=inputs[model][uid]
                outcomes[uid]=dict(pcm_hash=reference["pcm_sha256"][index],byte_match=receipt["byte_equal"][index],
                    partition_match=receipt["partition_equal"][index],other_pcm_partition_match=receipt["partition_equal"][1-index],
                    historical_DER_change_pp=reference["DER_delta_pp"])
            assert len(outcomes)==20
            rows[f"{model}/{side}"]=dict(meetings=outcomes,pooled_DER=overall(folder/"dscore.txt"),
                historical_DER=overall(historical_score),historical_score_sha256=hashlib.sha256(historical_score.read_bytes()).hexdigest(),recovered_partitions=sum(v["partition_match"] for v in outcomes.values()),
                recovered_byte_identical=sum(v["byte_match"] for v in outcomes.values()))
    p=here/"diarizen-cross/complete.json"
    pending=p.with_suffix(".pending")
    pending.write_text(json.dumps(rows,indent=1)+"\n")
    pending.replace(p)

if __name__=="__main__":
    main()
