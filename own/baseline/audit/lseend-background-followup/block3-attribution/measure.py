"""Sequential whole-meeting block-3 controls and registered-runtime comparisons."""
from contextlib import contextmanager
from importlib import metadata
import json
import os
from pathlib import Path
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"layers/independent"))
import audit as prior

import numpy as np
import torch
import torch.nn.functional as F
import yaml

MODE, scratch_dir, output_dir = sys.argv[1:]
TEMP, OUT = Path(scratch_dir), Path(output_dir)
SIDE = "B" if MODE=="B" else "A"
ARCH = prior.PF/SIDE/"run-dev-S5"
ORIGINAL = prior.read(ARCH/"command.json")
TREE = Path(ORIGINAL["command"][6]).parent
sys.path.insert(0,str(TREE))
if MODE!="alternate":
    sys.path.insert(0,ORIGINAL["env"]["PYTHONPATH"])
CFG = yaml.safe_load((ARCH/"evaluation.yaml").read_text())
MODEL_FILE = "nnet.model.onl_conformer_retention_enc_1dcnn_tfm_retention_enc_linear_non_autoreg_pos_enc_l2norm_emb_loss_mask"
from importlib import import_module
Model = import_module(MODEL_FILE).OnlineConformerRetentionDADiarization
SUB = ["ff1","retention","convolution","ff2","norm"]
ARMS = ["mean_exchange","optional_mask","position_identity","diagonal","reset_retention",
        "reset_retention_diagonal","reset_convolution","right_padding"]


def file(uid,key):
    return TEMP/(uid+"-"+key+".npy")


def digest(x):
    return prior.array_hash(x.detach().numpy() if torch.is_tensor(x) else x)


def delta(x,y):
    if torch.is_tensor(x):
        x = x.detach().numpy()
    if torch.is_tensor(y):
        y = y.detach().numpy()
    assert x.shape==y.shape
    diff = x-y
    return dict(max_abs=float(np.max(np.abs(diff))),rms=float(np.sqrt(np.mean(np.square(diff,dtype='float64')))),
                exact=bool(np.array_equal(x,y)))


def dec_delta(x,y):
    return dict(**delta(x,y),decisions=int(x.size),decision_changes=int(np.count_nonzero((x>0)!=(y>0))))


def probed(h,labels):
    s = prior.probe(h[0,:len(labels)].numpy(),labels,300)
    return {k:s[k] for k in ("adjusted","balanced_accuracy","shifted_balanced_accuracy",
                              "held_even_then_odd_confusion","eligible_speaker_indices","solo_counts_by_fold")}


def environment():
    versions = {}
    for pkg in ("torch","torchaudio","pytorch-lightning","numpy","scipy","librosa","soundfile","torchmetrics","PyYAML"):
        try:
            dist = metadata.distribution(pkg)
            versions[pkg] = dict(version=dist.version,location=str(dist.locate_file("")))
        except metadata.PackageNotFoundError:
            versions[pkg] = None
    sources = [Path(*MODEL_FILE.split(".")).with_suffix(".py"),Path("nnet/modules/retention.py"),
               Path("nnet/conformer/encoder.py"),Path("nnet/conformer/attention.py"),
               Path("datasets/feature.py"),Path("datasets/diarization_dataset_on_the_fly.py"),
               Path("train/oln_tfm_enc_dec_spk_pit_on_the_fly.py"),Path("train_dia_fintun_real.py")]
    assert Path(sys.modules[MODEL_FILE].__file__).resolve().is_relative_to(TREE)
    if MODE!="alternate":
        assert Path(sys.prefix).resolve()==Path(ORIGINAL["command"][4]).parent.parent
        assert torch.__version__.split("+")[0]=="1.13.0" and versions["pytorch-lightning"]["version"]=="1.8.2"
    else:
        assert torch.__version__=="2.5.1+cpu"
    return dict(python=sys.version,executable=sys.executable,versions=versions,torch_module=torch.__file__,
                torch_build=torch.__config__.show(),source_tree=str(TREE),source_sha256={str(p):prior.sha(TREE/p) for p in sources},
                original_command=ORIGINAL["command"],original_overlay=ORIGINAL["env"]["PYTHONPATH"],
                original_command_sha256=prior.sha(ARCH/"command.json"),config_sha256=prior.sha(ARCH/"evaluation.yaml"),
                requirements=(TREE/"requirements.txt").read_text().splitlines(),checkpoint_sha256=prior.sha(prior.CKPT))


def load_model():
    model = Model(n_speakers=CFG["data"]["num_speakers"],in_size=345,**CFG["model"]["params"])
    state = torch.load(prior.CKPT,map_location="cpu")
    assert all(k.startswith("model.") for k in state)
    model.load_state_dict({k[6:].replace("dec.attractor_decoder.layers.","dec.layers."):v for k,v in state.items()},
                          strict=True)
    return model.eval()


def dataset():
    from datasets.diarization_dataset_on_the_fly import KaldiDiarizationDataset
    c=CFG["data"]
    return KaldiDiarizationDataset(c["val_data_dir"],"val",chunk_size=c["val_chunk_size"],chunk_step=c["val_chunk_step"],
                  context_size=c["context_recp"],input_transform=c["feat_type"],frame_size=c["feat"]["win_length"],
                  frame_shift=c["feat"]["hop_length"],subsampling=c["subsampling"],rate=c["feat"]["sample_rate"],
                  label_delay=c["label_delay"],n_speakers=c["num_speakers"],use_last_samples=c["use_last_samples"],
                  shuffle=c["shuffle"])


def capture(model,ds,uid):
    idx, = [i for i,(rec,*_) in enumerate(ds.chunk_indices) if rec==uid]
    feat,lab,rec = ds[(idx,0)]
    assert rec==uid
    labels = lab.numpy().astype(bool)
    prev = prior.read(HERE.parent/f"layers/independent/{uid}.json")
    assert digest(feat)==prev["features_sha256"] and digest(labels)==prev["labels_sha256"]
    captures={}
    def hook(name):
        def retain(module,args,value):
            captures[name] = value.detach()
        return retain
    hooks = [model.enc.encoder.layers[i-1].register_forward_hook(hook(f"b{i}")) for i in (2,3,4)]
    try:
        model.enc([feat])
    finally:
        for h in hooks:
            h.remove()
    info = dict(length=len(feat),padded_length=captures["b2"].shape[1],features_sha256=digest(feat),
                labels_sha256=digest(labels),official_encoder={})
    for key,x in captures.items():
        score=probed(x,labels)
        assert abs(score["adjusted"]-prev["scores"]["block_"+key[1]]["adjusted"])<1e-12
        assert digest(x[0,:len(feat)])==prev["representations_sha256"]["block_"+key[1]]
        info["official_encoder"][key]=dict(sha256=digest(x),adjusted=score["adjusted"])
    info["block2_channel_mean_norm"] = float(captures["b2"][0,:len(feat)].mean(0).norm())
    if MODE=="A":
        for key,x in captures.items():
            np.save(file(uid,key),x.numpy())
        np.save(file(uid,"labels"),labels)
        np.save(file(uid,"window"),feat[:1000].numpy())
    else:
        for key,x in captures.items():
            assert digest(x)==digest(np.load(file(uid,key),mmap_mode="r"))
        assert digest(feat[:1000])==digest(np.load(file(uid,"window")))
    return info


def brief_decode(model,uid):
    x=torch.from_numpy(np.load(file(uid,"window")))
    labels=torch.from_numpy(np.load(file(uid,"labels"))[:len(x)].astype('float32'))
    saved,= ARCH.glob(f"outputs/**/preds/{uid}.npy")
    archived=np.load(saved,allow_pickle=False)
    def direct():
        return model.test([x],[len(x)],7)[0][0][:,1:-1].numpy().copy()
    base = direct()
    out=dict(feature_sha256=digest(x),checkpoint_sha256=prior.sha(prior.CKPT),
             direct_sha256=digest(base),archived_path=str(saved),archived_sha256=prior.sha(saved),
             archived_interior=dec_delta(base[:980],archived[:980]))
    assert out["archived_interior"]["decision_changes"]==0
    if MODE=="A":
        np.save(file(uid,"short_logits"),base)
    out["vs_pinned_A"]=dec_delta(base,np.load(file(uid,"short_logits")))
    if MODE in ("A","B"):
        from train.oln_tfm_enc_dec_spk_pit_on_the_fly import SpeakerDiarization
        task = SpeakerDiarization(CFG,model,None,None,None,None).eval()
        for tag,reference in (("original_labels",labels),("time_reversed_labels",labels.flip(0))):
            old = Path.cwd()
            try:
                with tempfile.TemporaryDirectory(dir=TEMP) as d:
                    os.chdir(d)
                    task.test_step(([x],[reference],[uid]),0)
                    path,=Path(d).glob(f"outputs/**/preds/{uid}.npy")
                    out[tag]=dec_delta(np.load(path),base)
                    os.chdir(old)
            finally:
                os.chdir(old)
            assert out[tag]["exact"]
        out["test_step_source"]=sys.modules[SpeakerDiarization.__module__].__file__
    if MODE=="A":
        handle=model.dec.pos_enc.register_forward_hook(lambda mod,args,out:torch.zeros_like(out))
        try:
            no_pos=direct()
        finally:
            handle.remove()
        out["zero_decoder_slot_positions"]=dict(**dec_delta(no_pos,base),
                    max_between_head_range=float(np.ptp(no_pos,axis=1).max()),
                    native_max_between_head_range=float(np.ptp(base,axis=1).max()))
    return out


def split_in_time(module,x,chunk):
    return torch.cat([module(z) for z in x.split(chunk,dim=1)],dim=1)


@contextmanager
def relpos_override(module,arm):
    def override(mod,args,output):
        (sin,cos),(mask,cross,inner) = output
        if arm=="position_identity":
            sin,cos=torch.zeros_like(sin),torch.ones_like(cos)
        if arm in ("diagonal","reset_retention_diagonal"):
            mask=mask * torch.eye(mask.shape[-1],dtype=mask.dtype)
        return ((sin,cos),(mask,cross,inner))
    handle=module.register_forward_hook(override)
    try:
        yield
    finally:
        handle.remove()


def study(model,uid,other):
    x=torch.from_numpy(np.load(file(uid,"b2")))
    labels=np.load(file(uid,"labels"))
    n=len(labels)
    y3=np.load(file(uid,"b3"),mmap_mode="r")
    y4=np.load(file(uid,"b4"),mmap_mode="r")
    third,fourth=model.enc.encoder.layers[2:4]
    ff,ret,conv,ff2,norm=third.sequential
    chunk=model.recurrent_chunk_size
    pos=ret.module.ret_pos
    (sin,cos),(mask,cross,inner)=pos(x.shape[1],chunkwise_recurrent=True)
    info=dict(input_sha256=digest(x),mask=dict(shape=list(mask.shape),sha256=digest(mask),
              future_nonzero=int(torch.triu(mask,1).count_nonzero()),past_nonzero=int(torch.tril(mask,-1).count_nonzero()),
              diagonal_min=float(mask.diagonal(dim1=-2,dim2=-1).min()),decay=pos.decay.tolist(),cross=cross.flatten().tolist(),
              inner_sha256=digest(inner),sin_sha256=digest(sin),cos_sha256=digest(cos)),
              sublayers={},arms={})
    baseline=third(x)
    b4=fourth(baseline)
    info["isolated_b3_vs_A"]=delta(baseline[0,:n],y3[0,:n])
    info["propagated_b4_vs_A"]=delta(b4[0,:n],y4[0,:n])
    info["frozen_input_b3"]=probed(baseline,labels)
    info["frozen_input_b4"]=probed(b4,labels)
    if MODE!="alternate":
        assert info["isolated_b3_vs_A"]["exact"] and info["propagated_b4_vs_A"]["exact"]
    if MODE!="A":
        return info
    z=x
    for name,sub in zip(SUB,third.sequential):
        z=sub(z)
        info["sublayers"][name]=dict(score=probed(z,labels),sha256=digest(z[0,:n]))
    assert torch.equal(z,baseline)
    other_labels=np.load(file(other,"labels"),mmap_mode="r")
    other_x=torch.from_numpy(np.load(file(other,"b2")))
    offset=other_x[0,:len(other_labels)].mean(0)-x[0,:n].mean(0)
    for arm in ARMS:
        current=x
        if arm in ("mean_exchange","right_padding"):
            current=x.clone()
            if arm=="mean_exchange":
                current[:,:n]+=offset
            else:
                assert current.shape[1]>n
                current[:,n:]=9.0
        z=ff(current)
        with relpos_override(pos,arm):
            if arm.startswith("reset_retention"):
                z=split_in_time(ret,z,chunk)
            elif arm=="optional_mask":
                z=ret.input_factor*z + ret.module_factor*ret.module(z,mask=torch.ones((1,1,z.shape[1]),dtype=torch.bool))
            else:
                z=ret(z)
        z=split_in_time(conv,z,chunk) if arm=="reset_convolution" else conv(z)
        z=norm(ff2(z))
        b=fourth(z)
        obs=dict(b3=probed(z,labels),b4=probed(b,labels),b3_change=delta(z[0,:n],baseline[0,:n]),
                 b4_change=delta(b[0,:n],b4[0,:n]),first_chunk_change=delta(z[0,:chunk],baseline[0,:chunk]))
        if arm in ("position_identity","optional_mask"):
            assert obs["b3_change"]["exact"] and obs["b4_change"]["exact"]
        info["arms"][arm]=obs
    return info


def main():
    limits=prior.limits()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    assert CFG["data"]["max_speakers"]==5 and CFG["model"]["params"]["recurrent_chunk_size"]==500
    env=environment()
    assert env["checkpoint_sha256"]=="5b1df8f050faabda0432a650567c0e4db9826e54ba7d709677bfe3e62db5a73e"
    model=load_model()
    selected=prior.SELECT
    results={uid:{} for uid in selected}
    with torch.no_grad():
        if MODE!="alternate":
            ds=dataset()
            for uid in selected:
                print(MODE,uid,"capture",flush=True)
                results[uid]["capture"]=capture(model,ds,uid)
            del ds
        for uid,other in (selected,selected[::-1]):
            print(MODE,uid,"controlled replay",flush=True)
            results[uid]["block3"]=study(model,uid,other)
            results[uid]["decoder"]=brief_decode(model,uid)
    data=dict(mode=MODE,environment=env,records=results,limits=prior.limits(),script_sha256=prior.sha(Path(__file__)),
              registration_sha256=prior.sha(HERE/"PROTOCOL.md"),prior_probe_sha256=prior.sha(Path(prior.__file__)))
    with (OUT/f"{MODE}.json").open("x") as f:
        json.dump(data,f,indent=2,allow_nan=False)
        f.write("\n")


if __name__=="__main__":
    main()
