"""Train the 3-second MC branch on an original train shard; check disjoint validation waveforms."""
import argparse
import importlib
import json
from pathlib import Path
import tarfile

import numpy as np
import torch

from baselines.mca_dcf_ds.author_mvdr import beamform
from baselines.mca_dcf_ds.paper_objective import paper_joint_loss, ratio_mask_target
from baselines.mca_dcf_ds.upstream import MCSeparator
from evaluation.io import digest
from evaluation.metrics import si_sdr
from experiments.notsofar_adapted_separation import invert_interior


class Shard:
    def __init__(self, receipt):
        record=json.loads(receipt.read_text())
        self.path=Path(record["path"])
        if digest(self.path)!=record["sha256"]: raise ValueError("Original shard checksum mismatch")
        self.sha=record["sha256"]
        self.records={}
        with tarfile.open(self.path) as tar:
            roster=json.load(tar.extractfile("utterances.map"))
            for sid,n in sorted(roster.items()):
                columns=json.load(tar.extractfile(sid+".json"))["columns"]
                offsets={}
                for name in ("mixture","gt_spk_direct_early_echoes","gt_spk_activity_scores"):
                    member=tar.getmember(sid+"."+name)
                    if member.size!=columns[name]["row_size"]*n:raise ValueError("Native array size mismatch")
                    offsets[name]=member.offset_data
                self.records[sid]=(n,columns,offsets)

    def crop(self,sid,start,length):
        n,cols,offsets=self.records[sid]
        if start<0 or start+length>n:raise ValueError("Invalid original waveform interval")
        def read(name):
            meta=cols[name]
            arr=np.memmap(self.path,mode="r",dtype=meta["dtype"],offset=offsets[name]+start*meta["row_size"],
                          shape=(length,*meta["shape"][1:])).astype(np.float32)
            scale=cols.get(name+"_scale")
            return arr/float(scale["values"]) if scale else arr
        mix=read("mixture")
        images=read("gt_spk_direct_early_echoes")[:,0,:]
        labels=read("gt_spk_activity_scores")
        if mix.shape!=(length,7) or images.shape!=labels.shape or images.shape[1] not in (1,2,3):
            raise ValueError("Wrong MC shard array layout")
        pad=3-images.shape[1]
        images=np.pad(images,((0,0),(0,pad)))
        labels=np.pad(labels,((0,0),(0,pad)),constant_values=-1)
        return mix,images,labels


def forward(model,stft,shard,sid,start):
    mix,images,labels=shard.crop(sid,start,48000)
    with torch.no_grad():
        x=torch.from_numpy(mix.T.copy()).cuda()[None]; gold=torch.from_numpy(images.T.copy()).cuda()[None]
        z=torch.complex(*stft(x,cplx=True))
        early=torch.complex(*stft(gold,cplx=True)).abs()
        ref=ratio_mask_target(early,z[:,0].abs())
        activity=torch.from_numpy(labels[np.arange(z.shape[-1])*256+512].T.copy()).cuda()[None]
        valid=(activity!=0).all(dim=1)[0]
        act=(activity>0).float()
    out=model(z.permute(0,1,3,2),act)
    loss=paper_joint_loss(act[:,:,valid],act[:,:,valid],out["speech_masks"][:,:,:,valid],ref[:,:,:,valid])["mask_mae"] if valid.any() else None
    return loss,(z,out,mix,images,valid)


@torch.inference_mode()
def validate(model,stft,data):
    model.eval();rows={}
    for sid,(n,_,_) in data.records.items():
        start=(n-48000)//2
        loss,(z,out,mix,images,valid)=forward(model,stft,data,sid,start)
        spec=z[0].cpu().numpy().astype(np.complex128)
        y,_=beamform(spec,out["speech_masks"][0].cpu().numpy().astype(np.float64),out["noise_mask"][0,None].cpu().numpy().astype(np.float64))
        wave=invert_interior(np.concatenate([spec[:1],y]),1024,256)
        a=1024;b=a+wave.shape[-1]
        if np.max(np.abs(wave[0]-mix[a:b,0]))>2e-5:raise ValueError("Release STFT waveform reconstruction changed")
        scored=[]
        for i,ref in enumerate(images[a:b].T):
            if np.linalg.norm(ref)<1e-5:continue
            scored.append(dict(slot=i,raw=si_sdr(ref,mix[a:b,0]),separated=si_sdr(ref,wave[i+1])))
        rows[sid]=dict(start=start,valid_frames=int(valid.sum()),mask_mae=None if loss is None else float(loss),sources=scored)
    pairs=[s for row in rows.values() for s in row["sources"]]
    return dict(recordings=len(rows),active_sources=len(pairs),raw_si_sdr_db=float(np.mean([s["raw"] for s in pairs])),
                separated_si_sdr_db=float(np.mean([s["separated"] for s in pairs])),per_source=rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("train","val","output","evidence"):p.add_argument(name,type=Path)
    p.add_argument("--stop-after-epoch", type=int, default=20, choices=range(1,21))
    a=p.parse_args(); a.output.mkdir(parents=True,exist_ok=True); a.evidence.mkdir(parents=True,exist_ok=True)
    train,val=Shard(a.train),Shard(a.val)
    if set(train.records)&set(val.records):raise ValueError("Train/validation ID leakage")
    torch.manual_seed(2026);torch.set_num_threads(2)
    cfg=json.loads(Path("configs/mca_joint_original_crops.json").read_text())
    conformer=dict(attention_dim=512, attention_heads=cfg["attention_heads"], linear_units=1024,
                   num_blocks=18, kernel_size=33, dropout_rate=.1)
    model=MCSeparator(channels=7,speakers=3,conformer_config=conformer).cuda()
    modeldir=Path("results/metrics/mca_joint_original_crops")
    parent=modeldir/"joint_final.pt"
    if digest(parent)!=json.loads((modeldir/"summary.json").read_text())["checkpoint_sha256"]:raise ValueError("Wrong parent separator")
    model.load_state_dict(torch.load(parent,map_location="cpu",weights_only=True,mmap=True)["mc"],strict=True)
    optim=torch.optim.Adam(model.parameters(),lr=1e-4)
    stft=importlib.import_module("css_conformer_noise_jointrain_800_sc.css_with_conformer.executor.feature").STFT(1024,256,window="hann",normalize=True).cuda()
    lock=dict(train=train.sha,val=val.sha,code=digest(__file__),initial_sha256=digest(parent),seed=2026,epochs=20,
              conformer=conformer, parent_training="Final epoch of local 8-head joint training on original training crops; its component monitoring previously included three validation scenes.",
              fixed_validation="Middle 3 seconds of every original validation recording in this shard. Known activity conditions three masks; fixed slot SI-SDR on reconstructed interior.",
              optimization="One ID-seeded 3 second crop per train recording per epoch. Original ternary activity as training input. Mask MAE on unambiguous frame centers. No validation selection.")
    protocol=a.evidence/"protocol.json"
    if protocol.exists() and json.loads(protocol.read_text())!=lock: raise ValueError("Experiment changed")
    protocol.write_text(json.dumps(lock,indent=2)+"\n")
    before=a.evidence/"before.json"
    if not before.exists():before.write_text(json.dumps(validate(model,stft,val),indent=2)+"\n")
    checkpoint=a.output/"latest.pt";history=[]
    if checkpoint.exists():
        state=torch.load(checkpoint,map_location="cpu",weights_only=True)
        if state["protocol_sha256"]!=digest(protocol):raise ValueError("Invalid resume")
        model.load_state_dict(state["model"]);optim.load_state_dict(state["optimizer"])
        history=state["history"];torch.set_rng_state(state["rng"]);torch.cuda.set_rng_state(state["cuda_rng"]);del state
    ids=sorted(train.records)
    for epoch in range(len(history),a.stop_after_epoch):
        model.train(); rng=np.random.default_rng(np.random.SeedSequence([2026,epoch])); measures=[]
        for ind in rng.permutation(len(ids)):
            sid=ids[ind]; n=train.records[sid][0]; start=int(rng.integers(n-48000+1))
            optim.zero_grad(set_to_none=True)
            loss,(_,_,_,_,valid)=forward(model,stft,train,sid,start)
            if loss is not None:
                loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),float("inf"),error_if_nonfinite=True);optim.step()
            measures.append(dict(id=sid,start=start,frames=int(valid.sum()),loss=None if loss is None else float(loss.detach())))
        history.append(dict(epoch=epoch+1,crops=measures))
        tmp=checkpoint.with_suffix(".writing")
        torch.save(dict(model=model.state_dict(),optimizer=optim.state_dict(),history=history,rng=torch.get_rng_state(),
                        cuda_rng=torch.cuda.get_rng_state(),protocol_sha256=digest(protocol)),tmp)
        tmp.replace(checkpoint)
        print(epoch+1,len(measures),flush=True)
    if len(history) < 20:
        return
    result=validate(model,stft,val);result.update(checkpoint_sha256=digest(checkpoint),epochs=20,train_records=len(ids))
    (a.evidence/"after.json").write_text(json.dumps(result,indent=2)+"\n")
    (a.evidence/"epochs.json").write_text(json.dumps(history,indent=2)+"\n")


if __name__=="__main__":main()
