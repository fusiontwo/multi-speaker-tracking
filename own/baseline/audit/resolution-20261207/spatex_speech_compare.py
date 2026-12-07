"""Pair frozen-scene and fresh-speech trials by development scene, gain and exact parent."""
import hashlib
import json
from pathlib import Path

here=Path(__file__).resolve().parent
branch=here.parents[1]/".artifacts/outputs/spatex-fixed4-single-radial-20261203/matched-supervision/single"
folder=here/"spatex-speech-resampling"


def load(path):
    return json.loads(path.read_bytes())


def compare(updates):
    old_path=branch/"levels/eval-128.json" if updates==128 else here/"spatex-3400/single.json"
    prior=load(old_path)
    new=load(folder/f"dev-{updates:03}.json")
    fixture=load(branch/"four/eval-128.json")
    assert fixture["checkpoint_sha"]==new["binding"]["parent"]
    assert fixture["binding"]["fixtures"]==new["binding"]["train_manifest"]
    assert new["adam"]==3096+updates
    if updates==128:
        assert prior["binding"]["fixtures"]==fixture["binding"]["fixtures"]
        old=prior["validation"]
    else:
        assert hashlib.sha256(old_path.read_bytes()).hexdigest()==new["binding"]["comparison"]
        old=prior["panels"]["validation"]["rows"]
    assert len(old)==len(new["rows"])==48
    result={}
    for key in ("joint","quiet_correct"):
        counts={}
        for x,y in zip(old,new["rows"],strict=True):
            assert (x["scene"],x["level"],x["quiet_target"])==(y["scene"],y["level"],y["quiet_target"])
            if x[key] is None:
                assert y[key] is None
                continue
            label=("correct" if x[key] else "wrong")+"_to_"+("correct" if y[key] else "wrong")
            counts[label]=counts.get(label,0)+1
        assert sum(counts.values())==(48 if key=="joint" else 32)
        result[key]=counts
    return dict(adam=new["adam"],parent=new["binding"]["parent"],fixed_checkpoint=prior.get("checkpoint_sha") or prior["checkpoint_sha256"],
                resampled_checkpoint=new["checkpoint"],paired_changes=result)


if __name__=="__main__":
    reports={n:compare(n) for n in (128,304) if (folder/f"dev-{n:03}.json").is_file()}
    (folder/"paired-development.json").write_text(json.dumps(reports,indent=1)+"\n")
