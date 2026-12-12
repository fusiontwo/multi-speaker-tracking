"""Recount source comparisons from every completed, bound single-target endpoint."""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[4]/".artifacts/outputs/spatex-fixed4-single-radial-20261203/bounded-epoch-2"

def read(p):
    return json.loads(p.read_bytes())

def main():
    result={}
    for arm in ("release85","original","radial"):
        summary=DATA/f"{arm}-scores.json"
        if not summary.is_file():
            continue
        result[arm]={}
        for split in ("historical","fresh"):
            rows=read(DATA/f"{split}-inputs.json")["rows"]
            assert [r["i"] for r in rows] == list(range(16))
            source=hashlib.sha256()
            counts=dict(normal=0,switched=0,joint=0,quiet=0)
            for meta in rows:
                file=DATA/arm/split/f"dev-{meta['i']}.json"
                source.update(hashlib.sha256(file.read_bytes()).digest())
                row=read(file)["row"]
                assert row["mix"] == meta["mix"] and row["dataset_index"] == meta["i"]
                assert meta["power"][0] != meta["power"][1]
                hits=[]
                for request in (0,1):
                    cue=row["cues"][str(request)]
                    assert cue["cue"]==meta["cue_hashes"][request]
                    scores=cue["si_snr"]
                    hits.append(scores[request] > scores[1-request])
                quiet_index=int(meta["power"][1]<meta["power"][0])
                counts["normal"]+=hits[0]
                counts["switched"]+=hits[1]
                counts["joint"]+=all(hits)
                counts["quiet"]+=hits[quiet_index]
            orig=read(summary)[split]["requested"]
            assert all(orig[key]==value for key,value in counts.items())
            result[arm][split]=dict(counts=counts,ordered_receipts_sha256=source.hexdigest())
    target=HERE/'independent-endpoints.json'
    tmp=target.with_suffix('.pending')
    tmp.write_text(json.dumps(result,indent=2)+'\n')
    tmp.replace(target)

if __name__=="__main__":
    main()
