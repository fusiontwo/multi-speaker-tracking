"""Evaluate the three matched Adam 3,400 branches on their registered train and dev fixtures."""
import argparse
import json
from pathlib import Path
import sys

here=Path(__file__).resolve().parent
root=here.parents[1]


def run(arm):
    if arm=="corrected":
        sys.path.insert(0,str(root/"audit/spatex-full-pair-training/direction/corrected"))
        import local
        local.modules()
    sys.path.insert(0,str(root/"audit/completion-20261203/spatex/single"))
    import functional as f
    from functional import s,torch
    folder=here/"spatex-3400"
    folder.mkdir(exist_ok=True)
    path=folder/(arm+".json")
    if path.exists():return
    ck=f.OUT.parent/"matched-supervision"/arm/"levels/checkpoint.pt"
    saved=torch.load(ck,map_location="cpu",weights_only=False)
    assert saved["global_step"]==3400 and saved["binding"]["arm"]==arm
    model=f.net.Net(**s.read(s.CFG)["model_params"]).cuda().eval()
    model.load_state_dict(saved["model"])
    out={}
    for split in ("gate","validation"):
        scenes=f.scene_table(split,s.read(s.HERE/"preflight.json"))
        rows=f.evaluate(model,scenes,range(16),(-9,0,9))
        assert len(rows)==48 and sum(r["quiet_target"] is not None for r in rows)==32
        out[split]=dict(rows=rows,joint=sum(r["joint"] for r in rows),
                        quiet=sum(bool(r["quiet_correct"]) for r in rows))
    tmp=path.with_suffix(".pending")
    tmp.write_text(json.dumps(dict(checkpoint_sha256=s.sha(ck),stage_step=saved["stage_step"],adam=3400,panels=out),indent=1))
    tmp.replace(path)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm",choices=["single","paired","corrected"])
    run(parser.parse_args().arm)
