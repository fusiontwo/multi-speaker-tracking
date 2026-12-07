"""Derive portable receipts without redistributing speech, transcript text or weights."""
import hashlib
import json
from pathlib import Path

here=Path(__file__).resolve().parent
audit=here.parent

def read(path):
    return json.loads(path.read_bytes())

def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()

def token_run(name):
    report=read(audit/"completion-20261203/dixtral"/name)
    src=Path(report["path"])
    rows=[]
    for line, speaker in zip((src/"generated.jsonl").read_text().splitlines(), report["speakers"], strict=True):
        record=json.loads(line)
        assert (record["cut"],record["speaker"])==(speaker["cut"],speaker["speaker"])
        tokens=record["continuation"]
        prefix=record["prompt"]+tokens
        assert record["returned"][:len(prefix)] == prefix
        assert all(t == 11 for t in record["returned"][len(prefix):])
        eos=tokens.index(2) if 2 in tokens else None
        item=dict(cut=record["cut"],speaker=record["speaker"],first_eos=eos,
                  generation_budget=record["max_new_tokens"],continuation_length=len(tokens))
        if speaker["loop"]["raw_continuation"]:
            period=speaker["loop"]["raw_continuation"]["period"]
            # Verify the word-period hypothesis against raw token IDs and prove minimal period.
            end=len(tokens)
            k=end-1
            while k>=period and tokens[k]==tokens[k-period]:
                k-=1
            begin=k+1-period
            assert tokens[begin:-period]==tokens[begin+period:]
            assert all(tokens[begin:-p]!=tokens[begin+p:] for p in range(1,period))
            assert eos is None and len(tokens)==record["max_new_tokens"]
            item.update(first_token=begin,period_ids=tokens[begin:begin+period],
                        periodic_tokens=end-begin,normalized_word_start=speaker["loop"]["final_normalized"]["start"])
        rows.append(item)
    return dict(native_batch_count=len(report["native_batches"]), streams=rows,
                archive_matches=report["all_normalized_identical"],cp_counts=report["cp_counts"],
                input_receipt=report["inputs_receipt"],file_sha256={p.name:digest(p)
                for p in src.iterdir() if p.is_file() and p.suffix in (".json",".jsonl",".npy")})

def traces(folder):
    a,b=[read(folder/side/"trace.json") for side in "AB"]
    assert a["ids"]==b["ids"] and a["initial"]==b["initial"] and a["chunk"]==b["chunk"]
    unequal=[i for i,(x,y) in enumerate(zip(a["calls"],b["calls"],strict=True)) if x["output"]!=y["output"]]
    return dict(recordings=a["ids"],calls=len(a["calls"]),unequal_module_returns=len(unequal),
                first_changed_call=(dict(call=unequal[0],module=a["calls"][unequal[0]]["name"]) if unequal else None),
                posterior_equal=a["first_posterior"]==b["first_posterior"],
                sha256=[d["first_posterior"]["sha256"] for d in (a,b)])

if __name__ == "__main__":
    out=dict(native=traces(audit/"final-20261206/nemo"),joint_precision_control=traces(here/"nemo-stream"),
             dixtral={name:token_run(path) for name,path in [("NOTSOFAR","result.json"),("AMI","ami-result.json")]})
    (here/"causal-receipts.json").write_text(json.dumps(out,indent=2)+"\n")
