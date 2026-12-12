"""Process verified NSF inputs as they arrive; terminal missing receipts are errors."""
import json
import subprocess
import sys
import time
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import independent as score


def main():
    score.control()
    keys=[f"nsf-{mode}-{side}" for mode in ("oracle","diar") for side in ("a","b")]
    while True:
        completed={}
        for key in keys:
            source=score.BOUND/(key+".json")
            if not source.is_file():
                continue
            dst=HERE/(key+".json")
            if not dst.exists():
                if not score.run(source):
                    raise RuntimeError(f"Independent scorer disagreement for {key}")
            r=json.loads(dst.read_bytes())
            assert r["verified"] and r["receipt_sha256"]==score.hash_bytes(source.read_bytes())
            assert r["source_sha256"]==score.hash_bytes(Path(score.__file__).read_bytes())
            completed[key]=r
        if len(completed)==4:
            summary={}
            for mode in ("oracle","diar"):
                a,b=(completed[f"nsf-{mode}-{side}"] for side in ("a","b"))
                assert set(a["per_session"])==set(b["per_session"]) and len(a["per_session"])==160
                summary[mode]=dict(A=a["counts"],B=b["counts"],tcpWER_A=a["tcpwer"],tcpWER_B=b["tcpwer"],
                    sessions_with_different_counts=sum(any(a["per_session"][i][k]!=b["per_session"][i][k] for k in score.KEYS)
                                                     for i in a["per_session"]))
            tmp=HERE/"nsf-complete.tmp"
            tmp.write_text(json.dumps(summary,indent=2)+"\n")
            tmp.replace(HERE/"nsf-complete.json")
            return
        reports=sorted(score.BOUND.glob("report-*.json"))
        if reports and json.loads(reports[-1].read_bytes()).get("final"):
            raise RuntimeError(f"Producer audit is terminal. Missing verified receipts: {set(keys)-set(completed)}")
        time.sleep(45)


if __name__=="__main__":
    main()
