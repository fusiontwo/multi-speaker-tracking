"""Prepare and verify an executable fixed-array source tree with the tested physical corrections."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

here=Path(__file__).resolve().parent
root=here.parents[1]
sys.path.insert(0,str(here.parent/"completion-20261203/spatex/single"))
import training_route

def manifest(folder):
    return {str(p.relative_to(folder)):hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(folder.rglob("*")) if p.is_file() and "__pycache__" not in p.parts}

def run():
    origin=training_route.prepare()
    base=root/".artifacts/outputs/spatex-spatial-corrections"
    base.mkdir(parents=True,exist_ok=True)
    dest=base/"source"
    with tempfile.TemporaryDirectory(dir=base) as tmp:
        model=Path(tmp)/"source"
        shutil.copytree(origin,model,ignore=shutil.ignore_patterns("__pycache__"))
        before=manifest(model)
        patches=[root/"patches"/k for k in ("spatex-freefield-arrival.patch","spatex-silent-activity.patch")]
        for diff in patches:
            subprocess.run(["patch","--batch","--forward","--no-backup-if-mismatch","-p1","-i",diff],cwd=model,check=True)
        after=manifest(model)
        changed={k:v for k,v in after.items() if v!=before[k]}
        assert set(changed)=={"src/training/dataset.py","src/training/network_TACDeFTAN2.py"}
        if dest.exists():
            if manifest(dest)!=after:raise ValueError("Existing prepared source changed")
        else:
            model.rename(dest)
        (here/"spatex-source.json").write_text(json.dumps(dict(upstream=training_route.BASE_REVISION,
            parent=str(origin),source=str(dest),parent_radial_patch=training_route.FIXED_SHA,
            patches={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in patches},
            source_before={k:before[k] for k in changed},source_after=changed),indent=1)+"\n")

if __name__=="__main__":run()
