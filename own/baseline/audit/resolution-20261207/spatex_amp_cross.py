"""Exchange only the predicted spectrum between batch sizes on remaining AMP dITD differences."""
import hashlib
import json
from pathlib import Path
import numpy as np
import torch


def restore(cap, spectrum, index):
    device=cap["scale"].device
    with torch.inference_mode(), torch.autocast("cuda"):
        y=torch.istft(spectrum.to(device),**cap["kwargs"])
        y=y[:,cap["hop"]:-(cap["rest"]+cap["hop"])]
        batch,mics=cap["mask"].shape
        y=y.reshape(batch,mics,-1)*cap["scale"]*cap["mask"][:,:,None]
        return y[index,cap["mask"][index].bool()].float().cpu().numpy()


def inspect(release,infer,model,items,rows,indices):
    group={}
    many=infer(model,items,group)
    result=[]
    for index in indices:
        one={}
        single,=infer(model,[items[index]],one)
        recorded=rows[index]
        a,b=single[0]["projected"],many[index][0]["projected"]
        assert a["waveform_sha256"]==recorded["b1"]["projected"]["waveform_sha256"]
        assert b["waveform_sha256"]==recorded["batched"]["projected"]["waveform_sha256"]
        z1=one["spectrum"]
        zg=group["spectrum"]
        m=len(z1)
        assert zg.shape==(len(items)*m,*z1.shape[1:])
        idx=slice(index*m,(index+1)*m)
        mixed=zg.clone(memory_format=torch.preserve_format)
        mixed[idx].copy_(z1)
        wave_g1=restore(one,zg[idx],0)
        wave_1g=restore(group,mixed,index)
        def sha(x): return hashlib.sha256(x.tobytes()).hexdigest()
        assert sha(restore(one,z1,0))==a["waveform_sha256"]
        assert sha(restore(group,zg,index))==b["waveform_sha256"]
        pairs=np.triu_indices(wave_g1.shape[0],1)
        cross_g1=release.score.independently_score(wave_g1,pairs)[0]
        cross_1g=release.score.independently_score(wave_1g,pairs)[0]
        changes=[]
        for j,(x,y) in enumerate(zip(a["lag"],b["lag"],strict=True)):
            if x!=y:
                changes.append(dict(mics=[int(axis[j]) for axis in pairs],single=x,group=y,
                    group_spectrum_single_inverse=int(cross_g1[j]),single_spectrum_group_inverse=int(cross_1g[j])))
        result.append(dict(uid=recorded["uid"],spectrum_max_abs_delta=float((z1-zg[idx]).abs().max()),
                           original_wave_sha256=[a["waveform_sha256"],b["waveform_sha256"]],pairs=changes))
    return result


def run(release,infer,directory,subsets):
    dest=directory.parents[1]/"spatex-amp-cross"
    dest.mkdir(exist_ok=True)
    validated=0
    for subset in subsets:
        corpus=None
        model=None
        for part in sorted(directory.glob(subset+"-*.json")):
            raw=part.read_bytes()
            row=json.loads(raw)
            scenes=row["scenes"]
            if "release_ditd_us" not in scenes[0]["b1"]["native"]:continue
            validated+=len(scenes)
            indices=[i for i,s in enumerate(scenes) if s["b1"]["projected"]["lag"]!=s["batched"]["projected"]["lag"]]
            if not indices:continue
            path=dest/part.name
            digest=hashlib.sha256(raw).hexdigest()
            if path.is_file():
                assert json.loads(path.read_bytes())["group_sha256"]==digest
                continue
            if model is None:
                config=row["config"]
                args=release.read(Path(config))["test_data"]
                n=10 if subset.startswith("10") else 9 if subset.startswith("9") else 8
                corpus=release.SavedTSETestset(str(release.score.get_subset_path(subset)),max_n_mics=n,
                    **{k:args[k] for k in ("alpha","d_model","azim_type")})
                model=release.load_model(config,str(release.score.TREE/"checkpoints/spatex_variable.pt"),"cuda").eval()
            start=int(part.stem.rsplit("-",1)[-1])
            assert [s["uid"] for s in scenes]==corpus.indices[start:start+len(scenes)]
            items=[corpus[i] for i in range(start,start+len(scenes))]
            result=inspect(release,infer,model,items,scenes,indices)
            pending=path.with_suffix(".pending")
            pending.write_text(json.dumps(dict(subset=subset,group_sha256=digest,scenes=result),indent=1)+"\n")
            pending.replace(path)
    if validated==3500:
        rows=[r for p in dest.glob("*.json") if p.name!="complete.json" for r in json.loads(p.read_bytes())["scenes"]]
        pairs=[pair for r in rows for pair in r["pairs"]]
        summary=dict(scenes_checked=validated,affected_scenes=len(rows),affected_pairs=len(pairs),
            lag_tracks_spectrum=sum(p["single_spectrum_group_inverse"]==p["single"] and
                                    p["group_spectrum_single_inverse"]==p["group"] for p in pairs),
            lag_tracks_inverse_batch=sum(p["single_spectrum_group_inverse"]==p["group"] and
                                         p["group_spectrum_single_inverse"]==p["single"] for p in pairs))
        pending=dest/"complete.pending"
        pending.write_text(json.dumps(summary,indent=1)+"\n")
        pending.replace(dest/"complete.json")
