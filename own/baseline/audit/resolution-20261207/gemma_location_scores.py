"""Replay local T1/T3 matching and silence-format counters on fixed substitute predictions."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here))
import gemma_t4_silence_scores as replay

a, b = replay.score_a, replay.score_b
fields = ("azimuth_degrees", "elevation_degrees", "distance_meters")


def inspect(rows, scenes, old_a, old_b):
    old = old_a.score_loc(rows,scenes,True)
    new = a.score_loc(rows,scenes,True)
    for first, second in ((old,old_b),(new,b)):
        independent = second.loc(rows,scenes,True)
        for key, value in independent.items():
            assert (value is None and first[key] is None) or abs(value-first[key]) < 1e-8
    primary = a.score_loc(rows,scenes)
    previous = old_a.score_loc(rows,scenes)
    assert all(previous[k]==v for k,v in primary.items() if k!="zero_speaker_all_none")
    recovered, invalid = [], []
    for r in rows:
        parsed = a.C.parse_fields(r["prediction"])
        src = a.present(scenes[r["id"]])
        matched, numeric = a.loc_errors(parsed,src,True)
        assert len(matched)==min(numeric,len(src))
        if len(old_a.loc_errors(parsed,src,True)[0]) < len(matched):
            recovered.append(r["id"])
        if not src and not numeric and not all((f,i) in parsed and parsed[f,i] is None for f in fields for i in (1,2)):
            invalid.append(r["id"])
    assert len(recovered) == new["n_az"] - old["n_az"]
    assert len(invalid) == old["zero_speaker_all_none"] - new["zero_speaker_all_none"]
    return dict(n=len(rows), recovered_numeric_ids=recovered, silent_incomplete_ids=invalid,
                secondary_before=old,secondary_after=new, registered_location_mae_unchanged=True)


def main():
    data = replay.outputs
    results={}
    with TemporaryDirectory() as temp:
        old = tuple(replay.original(module,Path(temp)) for module in (a,b))
        for split in ("test","rsl"):
            manifest = data/"data"/f"specs-{split}.jsonl"
            scenes = {r["id"]:r for r in map(json.loads,manifest.read_bytes().splitlines())}
            for condition in ("baseline","sft"):
                path = data/"eval"/f"{condition}-{split}.jsonl"
                assert "SUBSTITUTE" in json.loads(path.with_name(path.stem+"-run.json").read_bytes())["label"]
                rows = list(map(json.loads,path.read_bytes().splitlines()))
                for task in ("T1","T3"):
                    chosen = [r for r in rows if r["task"]==task]
                    assert len(chosen)==512
                    one = inspect(chosen,scenes,*old)
                    results["/".join((split,condition,task))] = dict(one,manifest_sha256=replay.sha(manifest),
                                                                  prediction_sha256=replay.sha(path))
    output=here/"gemma-location-scores.json"
    tmp=output.with_suffix(".pending")
    tmp.write_text(json.dumps(dict(original_revision=replay.revision,official_gemma_cells=0,
        corrected_scorer_sha256=[replay.sha(Path(m.__file__)) for m in (a,b)],results=results),indent=1,allow_nan=False)+"\n")
    tmp.replace(output)


if __name__=="__main__":
    main()
