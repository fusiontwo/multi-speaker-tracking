"""Verify the printed T4 prompt resolves to the bound source, on the original training and development manifests."""
import hashlib
import json
from pathlib import Path
import re
import sys

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parents[1] / "recipes/phasecoder_llm_20261202"))
import pllm_common as C


def inspect(split):
    file = C.OUT / "data" / f"specs-{split}.jsonl"
    data = file.read_bytes()
    results = {"locations":0, "ambiguous_before":0, "ambiguous_after":0, "t4_rows":0}
    changes = []
    dev_contrasts = []
    for line in data.splitlines():
        scene=json.loads(line)
        if split == "val" and len(scene["sources"]) == 2:
            both = scene["sources"]
            az, dm = C.snap_az(both[0]["az"]), C.snap_dist_dm(both[0]["dist"])
            if C.location_matches(both, az, dm) == [0,1]:
                for target in (0,1):
                    user = C.PROMPTS["T4"]["user"]["Specific location"][0].format(
                        azimuth=az, distance=f"{int(dm)/10:.1f}")
                    ambiguous = dict(task="T4",category="Specific location",target_source=target,
                                     answer=C.answer_t4(both[target]),user=user)
                    fixed = C.unique_training_question(scene,ambiguous)
                    closer = min(range(2),key=lambda j:both[j]["dist"])
                    assert fixed["category"].endswith("closer") == (closer == target)
                    assert fixed["answer"] == ambiguous["answer"] and fixed["user"] != ambiguous["user"]
                    dev_contrasts.append(dict(id=scene["id"],distances_m=[s["dist"] for s in both], target=target,
                                              initial_prompt=user, final_prompt=fixed["user"]))
        for qi,original in enumerate(scene["qa"]):
            if original["task"] != "T4":
                continue
            results["t4_rows"] += 1
            if original["category"] != "Specific location":
                assert C.unique_training_question(scene,original) is original
                continue
            results["locations"] += 1
            az=int(re.search(r"(\d+) degrees",original["user"])[1])
            printed_distance=re.search(r"([\d.]+)m\b",original["user"])[1]
            dm=f"{round(10*float(printed_distance)):02d}"
            matches=C.location_matches(scene["sources"],az,dm)
            target=original["target_source"]
            assert (target is None and not matches) or target in matches
            result=C.unique_training_question(scene,original)
            if len(matches)>1:
                results["ambiguous_before"] += 1
                assert result["category"] in ("Distance comparison closer","Distance comparison further")
                assert result["user"] in C.PROMPTS["T4"]["user"][result["category"]]
                ordered=sorted(matches,key=lambda i: scene["sources"][i]["dist"])
                assert ordered[0 if result["category"].endswith("closer") else -1]==target
                assert result["answer"]==original["answer"]==C.answer_t4(scene["sources"][target])
                changes.append(dict(id=scene["id"],question_index=qi,original=original["user"],matched=matches,
                    repaired=result["user"],target=target,answer_sha256=hashlib.sha256(result["answer"].encode()).hexdigest()))
            else:
                assert original is result
    return dict(manifest_sha256=hashlib.sha256(data).hexdigest(),**results,changes=changes,independent_collision_controls=dev_contrasts)


if __name__=="__main__":
    import torch
    result={s:inspect(s) for s in ("train","val")}
    ck=here.parent/"final-20261206/gemma/resume.pt"
    with ck.open("rb") as stream:
        identity=hashlib.file_digest(stream,"sha256").hexdigest()
    state=torch.load(ck,map_location="cpu",weights_only=False,mmap=True)
    fixes={(x["id"],x["question_index"]) for x in result["train"]["changes"]}
    exposures=sum(tuple(item) in fixes for row in state["history"] for item in row["samples"])
    result["resume"]=dict(checkpoint_sha256=identity, adam=state["global_step"],
        samples=state["next_sample"], prior_presentations_of_repaired_questions=exposures)
    assert state.get("t4_training_repair_sha256") or exposures==0
    print(json.dumps(result,indent=1))
