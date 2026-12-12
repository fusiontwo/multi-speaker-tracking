"""Rescore all NOTSOFAR-1 sessions in both installations under the mask-only variant."""
from pathlib import Path
from decimal import Decimal
import hashlib
import json
import sys

here=Path(__file__).resolve().parent
old=here.parent/"completion-20261203/dicow"
sys.path.insert(0,str(old))
import independent

def read(path):
    return json.loads(path.read_bytes())

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    target=read(here.parent/"final-20261206/dicow/comparison.json")
    sid=target["session"]
    speaker=target["target"][1]
    results={}
    for side in ("a","b"):
        folder=here/f"dicow-mask-native-{side}"/"native/single"
        fresh,=[p for p in folder.rglob("tcp_wer_hyp.json") if p.parent.name==sid]
        generated=json.loads(fresh.read_bytes(),parse_float=Decimal)
        keep=[s for s in generated if str(s["speaker"])==speaker]
        assert keep and len(keep)==len(generated)
        for mode in ("oracle","diar"):
            name=f"nsf-{mode}-{side}"
            origin=old/"recovery/verified"/(name+".json")
            archive=read(origin)
            roster=read(old/"speakers"/(name+".json"))
            assert archive["sessions"]==160
            assert roster["items"]==(777 if mode=="diar" else 758)
            assert len(roster["changed_companions"])==(1 if mode=="diar" else 0)
            if mode=="diar":
                changed,=roster["changed_companions"]
                assert changed["index"]==388 and changed["natural"]==[target["target"]]
            total=dict.fromkeys(independent.KEYS,0)
            scores={}
            for uid,row in sorted(archive["per_session"].items()):
                base=Path(archive["table"]).parent/"wer"/uid
                ref_path,hyp_path=base/"ref.json",base/"tcp_wer_hyp.json"
                assert digest(ref_path)==row["ref_sha256"] and digest(hyp_path)==row["hyp_sha256"]
                ref,hyp=[json.loads(p.read_bytes(),parse_float=Decimal) for p in (ref_path,hyp_path)]
                replaced=uid==sid and mode=="diar"
                if replaced:
                    assert row["cut_id"]==target["target"][0]
                    hyp=[s for s in hyp if str(s["speaker"])!=speaker]+keep
                counts,_=independent.compute(ref,hyp)
                if not replaced:
                    assert all(counts[k]==row[k] for k in total)
                for k in total: total[k]+=counts[k]
                scores[uid]=dict(counts=counts,source_hyp_sha256=row["hyp_sha256"],source_ref_sha256=row["ref_sha256"],
                                 singleton_generated_sha256=digest(fresh) if replaced else None)
            assert len(scores)==160 and total["length"]==archive["counts"]["length"]
            results[name]=dict(native_sha256=digest(origin),sessions=len(scores),retained_full_batches=roster["items"]//2,
                recomputed_singleton_rows=int(mode=="diar"),counts=total,per_session=scores,
                tcpWER_percent=str(Decimal(total["errors"])*100/Decimal(total["length"])))
    path=here/"dicow-mask-corpus.json"
    pending=path.with_suffix(".pending")
    pending.write_text(json.dumps(results,indent=1)+"\n")
    pending.replace(path)

if __name__=="__main__":
    main()
