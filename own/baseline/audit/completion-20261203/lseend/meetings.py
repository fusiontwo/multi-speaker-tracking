"""Full test split companion to the registered native dev layer probe."""
import csv
import hashlib
import json
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
DEV = HERE.parents[1]/"lseend-background-followup/layers"
sys.path.insert(0,str(DEV))
from run import native, probe, torch, np

def evaluate(uid, index, model, dataset, whole=False):
    feat, lab, recording = dataset[(index, 0)]
    assert recording == uid
    x = feat if whole else feat[:3000]
    labels = lab[:len(x)].numpy().astype(bool)
    hasharr = lambda a: hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
    captures = {'acoustic': x.numpy()}
    encoder = model.enc.encoder
    targets = [('projection',encoder.input_projection), ('projection_norm',encoder.layer_norm)]
    targets += [(f'block_{i+1}', mod) for i, mod in enumerate(encoder.layers)]
    hooks = []
    def hook_for(key):
        def record(module, args, result):
            captures[key] = result[0, :len(x)].detach().numpy().copy()
        return record
    try:
        for name, layer in targets:
            hooks.append(layer.register_forward_hook(hook_for(name)))
        logits, emb, _ = native.run(model, x)
    finally:
        for hook in hooks:
            hook.remove()
    captures.update(speaker_embedding=emb, speaker_posterior=torch.from_numpy(logits[:, 1:-1]).sigmoid().numpy())
    hyp_path = next((native.PF/'run-test-S5/outputs').rglob('preds/'+uid+'.npy'))
    saved = np.load(hyp_path, allow_pickle=False)
    if not whole:
        saved = saved[:2800]
    test = logits[:len(saved), 1:-1]
    assert test.shape == saved.shape
    same = float(np.mean((saved > 0) == (test > 0)))
    views = {}
    windows = [('whole',len(x),300)] if whole else [('300s',3000,300),('30s',300,30)]
    for duration, nframe, b in windows:
        lab = labels[:nframe]
        y = lab.argmax(1)
        baseline = probe(np.eye(lab.shape[1])[y], lab, b)
        if 'adjusted' in baseline:
            assert baseline['adjusted'] == 1 and baseline['shifted_balanced_accuracy'] == 0
        views[duration] = {'label_control':baseline,'stages':{k:probe(v[:nframe],lab,b) for k,v in captures.items()}}
    return {'stage_names':list(captures),'labels_sha256':hasharr(labels),'features_sha256':hasharr(x.numpy()),
            'source_posterior_file':str(hyp_path),'decisions_equal_fraction':same,
            'max_abs_logit_difference':float(np.max(np.abs(test-saved))), 'views':views}


def main():
    import h5py
    from datasets.diarization_dataset_on_the_fly import KaldiDiarizationDataset
    model,cfg=native.build()
    d=cfg["data"]
    ds=KaldiDiarizationDataset(data_dir=str(native.PF/"data-test"),data_type="val",
       chunk_size=d["val_chunk_size"],chunk_step=d["val_chunk_step"],context_size=d["context_recp"],
       input_transform=d["feat_type"],frame_size=d["feat"]["win_length"],frame_shift=d["feat"]["hop_length"],
       subsampling=d["subsampling"],rate=d["feat"]["sample_rate"],label_delay=d["label_delay"],
       n_speakers=d["num_speakers"],use_last_samples=d["use_last_samples"],shuffle=d["shuffle"])
    test={uid:i for i,(uid,*_) in enumerate(ds.chunk_indices)}
    assert len(test)==16
    rows=[]
    for split in ("dev","test"):
        folder=native.PF/f"run-{split}-S5"
        receipt=json.loads((folder/"score.json").read_bytes())["raw"]
        native_ref=receipt["per_recording"]
        keys=["total","missed detection","false alarm","confusion"]
        if split=="test":
            assert set(test)==set(native_ref)
        for k in keys:
            assert sum(v[k] for v in native_ref.values())==receipt["components"][k]
        for uid,v in sorted(native_ref.items()):
            layer=(DEV/"whole" if split=="dev" else HERE)/f"{uid}.json"
            if not layer.exists():
                obj=evaluate(uid,test[uid],model,ds,True)
                assert obj["decisions_equal_fraction"]>=.999
                tmp=layer.with_suffix(".tmp")
                tmp.write_text(json.dumps(obj,allow_nan=False,indent=1)+"\n")
                tmp.replace(layer)
            obj=json.loads(layer.read_bytes())
            assert obj["decisions_equal_fraction"]>=.999
            coef=d["feat"]["hop_length"]/d["feat"]["sample_rate"]
            with h5py.File(folder/"h5"/(uid+".h5"),"r") as f:
                predicted=int(np.any(f["T_hat"][:]>0.5,axis=0).sum())
            rows.append(dict(recording=uid,split=split,predicted_active_slots=predicted,
                             scoring_tick_s=coef,posterior_step_s=coef*d["subsampling"],
                             reference_spk_s=v["total"]*coef,miss_s=v["missed detection"]*coef,
                             fa_s=v["false alarm"]*coef,confusion_s=v["confusion"]*coef,
                             der_percent=100*(v["missed detection"]+v["false alarm"]+v["confusion"])/v["total"],
                             layers=str(layer.relative_to(HERE.parents[2]))))
    with (HERE/"meetings.csv").open("w") as f:
        out=csv.DictWriter(f,fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)


if __name__=="__main__":
    main()
