"""Intervene on the enrolled-speaker-independent DOA gate at a fixed, level-inverted validation mixture."""
import json
from pathlib import Path
import sys
import torch

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/"completion-20261203/spatex/single"))
import functional as f
from functional import s,np

def run():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    cfg=s.read(s.CFG)
    assert cfg["model_params"]["cue_mode"]=="doa_only"
    model=f.net.Net(**cfg["model_params"]).cuda().eval()
    pretrained=s.get_pt(s.TREE/"checkpoints/spatex_variable.pt",s.RELEASE)["model_state_dict"]
    file=f.OUT.parent/"matched-supervision/single/levels/checkpoint.pt"
    checkpoint=torch.load(file,map_location="cpu",weights_only=False)
    assert checkpoint["global_step"]==3400 and checkpoint["binding"]["arm"]=="single"
    learned=checkpoint["model"]
    assert set(learned)==set(pretrained)
    validation=f.scene_table("validation",s.read(s.HERE/"preflight.json"))
    assert len(validation)==16
    out=here/"spatex-intervention"
    out.mkdir(exist_ok=True)
    configs=[("fixed",learned,learned,()),("release",pretrained,pretrained,())]
    for groups in [("azim_embedding.",),("encoder.","decoder."),("mix_blocks.",)]:
        assert any(k.startswith(groups) for k in learned),groups
        for name,base,donor in [("restore",learned,pretrained),("ablate",pretrained,learned)]:
            configs.append((name+"_"+"_".join(k.rstrip(".") for k in groups),base,donor,groups))
    for name,base,donor,prefix in configs:
        output=out/(name+".json")
        if output.exists():continue
        model.load_state_dict({k:donor[k] if k.startswith(prefix) else v for k,v in base.items()})
        rows=[]
        with torch.inference_mode(),torch.autocast("cuda",dtype=torch.float16):
            for i,scene in enumerate(validation):
                for level in (-9,9):
                    b,images=f.batch(scene,0,level,False,False)
                    mix,_,en,_,mask,xyz,_=f.ds.unpack_batch(b,"cuda")
                    scores=[]
                    for cue in scene["cues"][:2]:
                        pred=model(mix,None,en,cue[None].cuda(),mic_mask=mask,mic_xyz=xyz)
                        wave=pred[0,0].float().cpu().double().numpy()
                        scores.append([float(f.si_snr(wave,x)) for x in images[:,0].double().numpy()])
                    winner=np.argmax(scores,axis=1)
                    quiet=0 if level==9 else 1
                    rows.append(dict(scene=i,level=level,si_snr=scores,joint=winner.tolist()==[0,1],
                                     quiet_correct=bool(winner[quiet]==quiet)))
        tmp=output.with_suffix(".pending")
        tmp.write_text(json.dumps(dict(fixed_sha256=s.sha(file),release_sha256=s.RELEASE,step=3400,
            groups=prefix,rows=rows,joint=sum(r["joint"] for r in rows),quiet=sum(r["quiet_correct"] for r in rows)),indent=1))
        tmp.replace(output)

if __name__=="__main__":run()
