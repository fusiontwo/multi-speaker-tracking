"""Bind actual sampler draws to the five published curriculum intervals and the current checkpoint."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import sys

here = Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent / "final-20261206"))
import gemma


def verify():
    data = gemma.M.C.OUT / "data"
    paper = data / "phasecoder-v2-example_paper.tex"
    table = paper.read_text().split(r"\label{table:curriculum}",1)[1].split(r"\end{tabular}",1)[0]
    paper_rows = [[int(value.strip()) for value in match.split("&")] for match in
                  re.findall(r"^\s*(\d+\s*&[\d\s&]+)\\\\", table, re.M)]
    assert len(paper_rows)==5
    train = gemma.M.Store("train")
    repairs = gemma.repair_training_questions(train)
    additions = gemma.complete_training_pools(train)
    assert Counter(q['task'] for q in additions.values()) == {'T2':100,'T4':2000}
    assert Counter(q['answer'] for q in additions.values() if q['task']=='T2') == {'yes':50,'no':50}
    assert all(sid in train.index for sid,qi in additions)
    for (sid,qi),q in additions.items():
        scene = train.scenes[sid]
        if q['task'] == 'T2':
            truth = gemma.specs.t2_truth(q['category'],gemma.specs.present(scene),q['threshold'])
            assert truth == (q['answer'] == 'yes')
        else:
            target = q['target_source']
            source = scene['sources'][target] if target is not None else None
            assert source is None or not source['dropped']
            assert q['answer'] == gemma.data.C.answer_t4(source)
            assert gemma.data.C.unique_training_question(scene,q) is q
            assert all(q['category'] != old['category'] and q['answer'] != old['answer']
                       for old in scene['qa'][:qi] if old['task']=='T4')
    schedule = gemma.sampler(train)
    ck = gemma.OUT / "resume.pt"
    saved = gemma.torch.load(ck,map_location="cpu",mmap=True,weights_only=False)
    changes={(row["id"],row["question_index"]) for row in json.loads((here/"gemma-question-binding.json").read_bytes())["train"]["changes"]}
    assert set(repairs)==changes
    flat=[x for stage in schedule for x in stage]
    assert all(list(map(tuple,row["samples"]))==flat[8*i:8*i+8] for i,row in enumerate(saved["history"]))
    result=[]
    for signed,stage in zip(paper_rows,schedule,strict=True):
        lo,hi,*published = signed
        assert len(stage)==8*(hi-lo)
        targets=Counter(train.scenes[sid]["qa"][i]["task"] for sid,i in stage)
        distinct=Counter(train.scenes[sid]["qa"][i]["task"] for sid,i in set(stage))
        assert [distinct[task] for task in ("T1","T2","T3","T4")] == published
        result.append(dict(start=lo,end=hi, paper_samples_per_task=dict(zip(("T1","T2","T3","T4"),published)),
            local_distinct_qa=distinct, actual_presentations=targets,
            distinct_recordings_per_task={t:len({sid for sid,i in stage if train.scenes[sid]["qa"][i]["task"]==t})
                                          for t in distinct},
            repaired_t4_presentations=sum(row in changes for row in stage)))
    first=next(i//8+1 for i,row in enumerate(flat) if row in changes)
    return dict(paper_tex_sha256=hashlib.sha256(paper.read_bytes()).hexdigest(), doi="10.48550/arXiv.2601.21124",
                verified_prefix_Adam=saved["global_step"],verified_prefix_entries=len(saved["history"])*8,
                added_training_QA=dict(Counter(q["task"] for q in additions.values())),
                added_QA_sha256=hashlib.sha256(json.dumps(sorted(additions.items()),sort_keys=True).encode()).hexdigest(),
                first_new_QA_update=next(i//8+1 for i,row in enumerate(flat) if row in additions),
                first_affected_T4_update=first, local_optimizer_updates=len(flat)//8, stages=result)


if __name__=="__main__":
    print(json.dumps(verify(),indent=1))
