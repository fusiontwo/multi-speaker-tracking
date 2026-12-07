"""Cross source speech and room responses at matched physical levels on the fixed-4 development panel."""
import hashlib
from pathlib import Path
import random
import sys
from unittest.mock import patch

import numpy as np
import torch

here = Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent / "completion-20261203/spatex/single"))
import functional as f
from functional import ds,s


def capture(dataset, i, receipt):
    spatialize = ds.spatialize_source
    paths, dry = [], []
    load = ds._load_wav
    def remember(path,*args,**kwargs):
        wave = load(path,*args,**kwargs)
        paths.append(path)
        return wave
    def record(wave,angle,*args,**kwargs):
        dry.append((wave,angle,kwargs["rir"]))
        return spatialize(wave,angle,*args,**kwargs)
    with patch.object(ds,"spatialize_source",record), patch.object(ds,"_load_wav",remember):
        example = dataset[i]
    # Official code computes the target twice (target and its room contribution).
    assert len(dry)==4 and torch.equal(dry[0][0],dry[1][0]) and np.array_equal(dry[0][2],dry[1][2])
    assert str(paths[0])==receipt["source_utterances"][0] and str(paths[2])==receipt["source_utterances"][1]
    assert s.tensor_hash(example["source_components"][0]) == receipt["target_paths"][0]["image"]
    assert s.tensor_hash(example["source_components"][1]) == receipt["target_paths"][1]["image"]
    different = []
    for position,file in enumerate((paths[0],paths[2])):
        candidates = [p for p in sorted(Path(file).parent.parent.rglob("*.flac")) if str(p) not in paths]
        other = candidates[0]
        different.append((ds._load_wav(str(other),8000,16000,random.Random(801+i+position)),str(other)))
    return dict(dry=[dry[0][0],dry[2][0]], rir=[dry[0][2],dry[2][2]],
                angles=[dry[0][1],dry[2][1]], other=different,
                source_paths=[str(paths[0]),str(paths[2])])


def example(known, room, speech, alternative=False, exchange=False):
    # Apply the requested source to the same microphone RIR in native channel order.
    # Match each image's physical RMS at the reference mic before the registered ±9 dB intervention.
    images = known["images"].clone()
    for k in (0,1):
        selected = 1-k if exchange else k
        waveform = speech["other"][selected][0] if alternative else speech["dry"][selected]
        im = ds.spatialize_source(waveform,room["angles"][k],4,.04,8000,rir=room["rir"][k])
        level = torch.linalg.vector_norm(images[k,0].double()) / torch.linalg.vector_norm(im[0].double())
        assert torch.isfinite(level) and level>0
        images[k,:4] = im*float(level)
        assert abs(float(torch.linalg.vector_norm(images[k,0].double()) / torch.linalg.vector_norm(known["images"][k,0].double()))-1)<1e-6
    return dict(known,images=images)


def main():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    cfg=s.read(s.CFG)
    assert cfg["model_params"]["cue_mode"]=="doa_only"
    manifest=s.read(s.HERE/"preflight.json")
    raw={}
    tables={}
    for split, section, seed in (("train","train",230),("dev","val",42)):
        key="gate" if split=="train" else "validation"
        data=ds.LibriSpeechTSEDataset(**cfg[section+"_data"],random_seed=seed,return_source_components=True)
        data.set_epoch(0)
        raw[split]=[capture(data,i,row) for i,row in enumerate(manifest["sets"][key]["rows"])]
        tables[split]=f.scene_table(key,manifest)
    ck=f.OUT.parent/"matched-supervision/single/levels/checkpoint.pt"
    state=torch.load(ck,map_location="cpu",weights_only=False)
    assert state["global_step"]==3400 and state["binding"]["arm"]=="single"
    release=s.get_pt(s.TREE/"checkpoints/spatex_variable.pt",s.RELEASE)["model_state_dict"]
    model=f.net.Net(**cfg["model_params"]).cuda().eval()
    destination=here/"spatex-crossed-scenes"
    destination.mkdir(exist_ok=True)
    panels=[("train","train",False,False),("dev","dev",False,False),("train","dev",False,False),
            ("dev","train",False,False),("train","train",True,False),("train","train",False,True)]
    for room,speech,other,exchange in panels:
        name=f"{room}_room-{speech}_speech"+("-new_utterance" if other else "-swapped" if exchange else "")
        output=destination/(name+".json")
        if output.exists():
            continue
        rows=[]
        for i,known in enumerate(tables[room]):
            scene=example(known,raw[room][i],raw[speech][i],other,exchange)
            if room==speech and not other and not exchange:
                torch.testing.assert_close(scene["images"],known["images"],rtol=1e-5,atol=1e-6)
                # Preserve the registered waveform bytes for the native controls.
                scene=known
            rows.append(scene)
        report={}
        for tag,params in (("single_adam_3400",state["model"]),("variable_epoch_85",release)):
            model.load_state_dict(params)
            scores=f.evaluate(model,rows,range(16),(-9,9))
            report[tag]=dict(rows=scores,joint=sum(v["joint"] for v in scores),
                             quiet=sum(bool(v["quiet_correct"]) for v in scores))
        origins=[dict(source_paths=[p for _,p in r["other"]] if other else r["source_paths"],
                      rir_sha256=[hashlib.sha256(v.tobytes()).hexdigest() for v in g["rir"]],
                      actual_azimuths=g["angles"]) for g,r in zip(raw[room],raw[speech],strict=True)]
        s.dump(output,dict(panel=name,checkpoint_sha256=s.sha(ck),release_sha256=s.RELEASE,
                           swapped_speech=exchange,origins=origins,results=report))


if __name__=="__main__":
    main()
