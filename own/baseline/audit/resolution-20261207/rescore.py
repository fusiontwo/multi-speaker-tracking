"""Re-score the 35 registered PASS conditions from both original prediction rosters."""
import ast
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ART = ROOT / ".artifacts"
BINDINGS = ROOT / "audit/completion-20261203/acceptance/pass-bindings.json"
FROZEN = ROOT / "tools/acceptance_test.py"


def run(cmd):
    return subprocess.check_output(list(map(str, cmd)), text=True)


def asr(folder, model):
    import meeteval
    from decimal import Decimal
    totals = [0,0]
    ids = set()
    tables = list(folder.glob("decode/exp/*/*/*/all_session_wer.csv" if model=="dicow" else
                              "group-*/attempt-*/decode/*/*/all_session_wer.csv"))
    metric = "tcp" if model=="dicow" else "cp"
    for table in tables:
        with table.open() as f:
            for row in csv.DictReader(f):
                sid = row["session_id"]
                assert sid not in ids
                ids.add(sid)
                stem = table.parent / "wer" / sid
                ref = meeteval.io.load(stem/"ref.json")
                hyp = meeteval.io.load(stem/"tcp_wer_hyp.json")
                if not len(hyp):
                    hyp = meeteval.io.SegLST([dict(session_id=sid, start_time=Decimal(0), end_time=Decimal(0), speaker="", words="")])
                scored = meeteval.wer.tcpwer(ref,hyp,collar=5) if model=="dicow" else meeteval.wer.cpwer(ref,hyp)
                (key, value), = scored.items()
                assert key==sid and (value.errors,value.length)==tuple(int(float(row[metric+"_"+k])) for k in ("errors","length"))
                totals[0]+=value.errors
                totals[1]+=value.length
    return dict(n=len(ids), errors=totals[0], words=totals[1], score=100*totals[0]/totals[1])


def score(entry, side, i):
    model=entry["model"]
    folder=ROOT/side["run"]
    arch=ART/"src/diarizen"
    if model=="community":
        script=next(ast.literal_eval(n.value) for n in ast.parse(FROZEN.read_text()).body
                    if isinstance(n,ast.Assign) and any(isinstance(t, ast.Name) and t.id=="RESCORE" for t in n.targets))
        result=json.loads(run([ART/"env/community/bin/python","-I","-c",script,folder]))
        assert result["uris"]==result["roster"]
        score=result["DER_percent"]
        bound=result["rounding_bound_percent"]
        n=result["files"]
    elif model=="diarizen":
        cmd=json.loads((folder/"command.json").read_bytes()) if (folder/"command.json").exists() else [None]*3+["sdm"]
        mode=cmd[3]
        ref={"sdm":arch/"recipes/diar_ssl/data/AMI_AliMeeting_AISHELL4/test/AMI/rttm",
             "alimeeting":arch/"recipes/diar_ssl/data/AMI_AliMeeting_AISHELL4/test/AliMeeting/rttm",
             "voxconverse":folder/"reference.txt","nsf":ART/"data/diarizen-nsf-reference/rttm",
             "msdwild":ART/"data/diarization-benchmarks/msdwild/rttm"}[mode]
        hyps=sorted(folder.glob("*.rttm"))
        command=[ART/"env/diarizen-gpu/bin/python",arch/"dscore/score.py","-r",ref,"-s",*hyps,"--collar","0","--n_digits","15"]
        output=run(command)
        score=float(next(l.split()[3] for l in output.splitlines() if "OVERALL" in l))
        result=dict(reference=str(ref),scorer=str(command[1]),overall=next(l for l in output.splitlines() if "OVERALL" in l))
        # Some historical dscore receipts are serialized to fewer decimal places.
        sys.path.insert(0,str(ROOT/"tools"))
        from diarization_score_files import diarizen_score_file
        record=diarizen_score_file(folder,mode,ROOT)
        previous=next(l.split()[3] for l in record.read_text().splitlines() if "OVERALL" in l)
        assert round(score,len(previous.partition(".")[2]))==float(previous)
        bound=0.5*10**(-len(previous.partition(".")[2]))+1e-13
        n=len(hyps)
    else:
        env=("dicow-official-torch270" if i==0 else "dicow-official-torch270-b") if model=="dicow" else ("dixtral" if i==0 else "dixtral-independent")
        result=json.loads(run([ART/"env"/env/"bin/python","-IB",__file__,"asr",folder,model]))
        score,n=result["score"],result["n"]
        bound=1e-12
    old=float(entry["observed"][i])
    return dict(run=side["run"], measure=entry["metric"], rescored=score, previous=old,
                counts_or_details=result, passed=n==side["n"] and abs(score-old)<=bound and
                abs(score-float(entry["target"]))<=float(entry["allowed_tolerance"]))


def main():
    if sys.argv[1:2]==["asr"]:
        print(json.dumps(asr(Path(sys.argv[2]),sys.argv[3])))
        return
    bindings=json.loads(BINDINGS.read_bytes())["conditions"]
    dest=HERE/"rescored"
    dest.mkdir(exist_ok=True)
    for cid,entry in bindings.items():
        for i,side in enumerate(entry["sides"]):
            p=dest/f"{cid}-{'AB'[i]}.json"
            key=hashlib.sha256(json.dumps(side,sort_keys=True).encode()).hexdigest()
            if p.exists() and json.loads(p.read_bytes())["binding"]==key and json.loads(p.read_bytes())["passed"]:
                continue
            result=score(entry,side,i)
            result.update(condition_id=cid,binding=key,at=datetime.now(timezone.utc).isoformat())
            tmp=p.with_suffix(".pending")
            tmp.write_text(json.dumps(result,indent=1)+"\n")
            tmp.replace(p)
            print(cid,i,result["passed"],flush=True)
    assert len(list(dest.glob("*.json")))==70 and all(json.loads(p.read_bytes())["passed"] for p in dest.glob("*.json"))


if __name__=="__main__":
    main()
