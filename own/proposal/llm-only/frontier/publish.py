"""Verify all six plots against the raw results before replacing the public versions."""
from pathlib import Path
import json
import shutil
import sys
from tempfile import TemporaryDirectory

from prompts import BASE, ROOT, sha
sys.path.insert(0,str(ROOT/"evaluation"))
sys.path.insert(0,str(BASE.parent/"comparison-30b"))
from plot import ARCHIVED_30B, FIGURE_STEMS, FRONTIER_LABELS, FRONTIER_RESULTS, render
from verify_scores import main as verify_scores


def main():
    raw = BASE/"results"
    public = ROOT/"figures"
    stage = raw/"figures"
    receipt = json.loads((raw/"receipt.json").read_text())
    assert receipt["model"]=="gpt-6.2-astra" and receipt["total"]==902
    stems = [f"{stem}.{ext}" for stem in FIGURE_STEMS for ext in ("pdf","svg","png")]
    assert set(stems)=={p.name for p in stage.iterdir()}
    verify_scores(FRONTIER_RESULTS,stage,astra=raw)
    with TemporaryDirectory() as tmp:
        render(FRONTIER_RESULTS,Path(tmp),FRONTIER_LABELS)
        for name in stems:
            assert (Path(tmp)/name).read_bytes()==(stage/name).read_bytes(),name
    old_path=BASE.parent/"comparison-30b/results/original-30b/verification.json"
    if not old_path.exists():
        old_path=BASE.parent/"comparison-30b/results/verification.json"
    baseline=json.loads(old_path.read_text())["sha256"]
    ARCHIVED_30B.mkdir(parents=True,exist_ok=True)
    for name in stems:
        expected=next(v for k,v in baseline.items() if Path(k).name==name)
        dest=ARCHIVED_30B/name
        if not dest.exists():
            assert sha((public/name).read_bytes())==expected
            shutil.copy2(public/name,dest)
        assert sha(dest.read_bytes())==expected
    for name in stems:
        target=(public/name).with_suffix(".partial")
        shutil.copyfile(stage/name,target)
        target.replace(public/name)
    checked=[public/name for name in stems]+list(FRONTIER_RESULTS.glob("*.csv"))+[FRONTIER_RESULTS/"cases.json"]
    checked += [raw/name for name in ("settings.json","predictions.csv","details.jsonl","receipt.json")]
    manifest=dict(model=receipt["model"],display_name=receipt["display_name"],models=FRONTIER_LABELS,evaluated=receipt["total"],
                  counts=receipt["counts"],exports=len(stems),independent_score_check=True,
                  sha256={str(p.relative_to(ROOT)):sha(p.read_bytes()) for p in checked})
    path=raw/"verification.json"
    tmp=path.with_suffix(".partial")
    tmp.write_text(json.dumps(manifest,indent=2)+"\n")
    tmp.replace(path)
    print(f"Published and verified {len(stems)} files.")

if __name__=="__main__":
    main()
