"""Run the RPNSD author network on complete AMI meetings, with the DOVER oracle SAD/count protocol."""
import argparse
from argparse import Namespace
import functools
import json
from pathlib import Path
import pickle
import subprocess
import tempfile

import numpy as np
import soundfile as sf
import torch
from torch import nn
import yaml

from common.file_hash import sha256_file
from evaluation.intervals import merge, intersect
from evaluation.io import read_rttm_recording
from scripts.train_dover_rpn_adaptation import bind_author_code


class TiledBackbone(nn.Module):
    """Keep the true global stride-16 feature map and both sides of each convolution boundary."""
    def __init__(self, network, width):
        super().__init__()
        self.network=network
        self.width=width

    def forward(self, x):
        halo=1024
        length=x.shape[-1]
        pieces=[]
        for begin in range(0,length,self.width):
            left=max(0,begin-halo)
            end=min(begin+self.width,length)
            right=min(end+halo,length)
            feat=self.network(x[...,left:right].contiguous())
            skip=(begin-left)//16
            stop=None if end==length else skip+(end-begin)//16
            pieces.append(feat[...,skip:stop].contiguous())
        return torch.cat(pieces,-1)


class ProposalHead(nn.Module):
    def __init__(self, align, classify):
        super().__init__()
        self.align,self.classify=align,classify

    def forward(self, features, rois):
        return torch.cat([self.classify(self.align(features,r)) for r in rois.split(16)])


def bounded(model, width):
    if width < 16 or width%16:
        raise ValueError("Backbone tile must be aligned to the 16-frame feature stride")
    if model.training:
        raise ValueError("RPNSD inference expects frozen batch normalization")
    model.RCNN_base=TiledBackbone(model.RCNN_base,width)
    model.RCNN_roi_align=ProposalHead(model.RCNN_roi_align,model._head_to_tail)
    model._head_to_tail=lambda encoded:encoded


def postprocess_proposals(cluster_nms, sid, detections, gold, destination):
    # DOVER uses the reference count and SAD only after native acoustic proposals exist.
    recipe=Namespace(thres=0.5,cluster_type="kmeans",merge_seg=1,merge_len=0,min_len=0,remove_short=0)
    clustered=cluster_nms.cluster(detections,{sid:len({r[0] for r in gold})},recipe)
    pred=cluster_nms.apply_nms(clustered,0.3,torch.device("cpu"))
    pred=cluster_nms.post_process(pred,recipe)
    raw=destination/"original_postprocess.rttm"
    cluster_nms.write_rttm(pred,str(raw),1)
    sad=merge([(lo,hi) for _,lo,hi in gold])
    filtered=destination/"filtered.rttm"
    with filtered.open("w") as stream:
        for turn in read_rttm_recording(raw,sid):
            for lo,hi in intersect([(turn["start"],turn["end"])],sad):
                print(f"SPEAKER {sid}.Mix-Headset 1 {lo:.7f} {hi-lo:.7f} <NA> <NA> {turn['speaker']} <NA> <NA>",file=stream)
    return raw, filtered


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("rpnsd","faster","checkpoint","audio","reference","out"):
        p.add_argument(key,type=Path)
    p.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    p.add_argument("--verify-tiles",action="store_true")
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(7)
    torch.set_num_threads(1)
    np.random.seed(7)
    bind_author_code(a.rpnsd,a.faster,a.out)
    from model.faster_rcnn.resnet import resnet
    from model.utils.config import cfg, _merge_a_into_b, edict
    from sklearn.cluster import KMeans
    import cluster_nms
    import feature
    from utils import evaluate_no_nms
    _merge_a_into_b(edict(yaml.safe_load((a.rpnsd/"cfgs/res101.yml").read_text())),cfg)
    cksha=sha256_file(a.checkpoint)
    state=torch.load(a.checkpoint,map_location="cpu",weights_only=True)["model"]
    model=resnet(state["RCNN_cls_score.weight"].shape[0],101,pretrained=None)
    model.create_architecture()
    model.load_state_dict(state,strict=True)
    model.to(a.device)
    model.eval()
    del state
    # The RPNSD repo pins sklearn 0.22.1; its dense k-means defaults were ten restarts and Elkan.
    cluster_nms.KMeans=functools.partial(KMeans,n_init=10,algorithm="elkan")
    references={}
    for line in a.reference.read_text().splitlines():
        f=line.split()
        sid=f[1].removesuffix(".Mix-Headset")
        references.setdefault(sid,[]).append((f[7],float(f[3]),float(f[3])+float(f[4])))
    if len(references)!=16 or set(references)!={p.stem for p in a.audio.glob("*.flac")}:
        raise ValueError("Expected the complete 16-meeting AMI IHM test set")
    tile_width=8192
    for sid in sorted(references):
        dest=a.out/sid
        dest.mkdir(exist_ok=True)
        proof=dest/"complete.json"
        wav=a.audio/(sid+".flac")
        if proof.exists():
            rec=json.loads(proof.read_text())
            if (rec["checkpoint_sha256"]!=cksha or rec["original_audio_sha256"]!=sha256_file(wav) or
                    rec["prediction_sha256"]!=sha256_file(dest/"filtered.rttm")):
                raise ValueError(f"Saved inference changed: {sid}")
            continue
        with tempfile.TemporaryDirectory(dir=dest) as scratch:
            converted=Path(scratch)/"mono8k.wav"
            pcm=Path(scratch)/"uncompressed.wav"
            # Decode original lossless FLAC before using the RPNSD recipe's SoX -R 8 kHz resampler.
            with sf.SoundFile(wav) as src, sf.SoundFile(pcm,"w",src.samplerate,1,subtype="PCM_16") as writer:
                for block in src.blocks(blocksize=65536,dtype="int16",always_2d=True):
                    writer.write(block[:,0])
            subprocess.run(["sox","-R","-t","wav",str(pcm),"-r","8000","-t","wav",str(converted)],check=True)
            x,sr=sf.read(converted,dtype="float32")
            if sr!=8000 or x.ndim!=1:
                raise ValueError("Wrong RPNSD evaluation audio")
            if a.verify_tiles:
                # Exercise interior boundaries of multiple tiles on a single original speech excerpt.
                x=x[60*sr:90*sr]
            obs=torch.from_numpy(feature.transform(feature.stft(x,512,80),None))[None]
            params=Namespace(output_dir=str(dest),batch_size=1,rate=8000,frame_shift=80,use_gpu=a.device=="cuda")
            loader=[([sid],obs,None)]
            if a.verify_tiles:
                evaluate_no_nms(loader,model,a.device,params)
                before=pickle.loads((dest/"detections.pkl").read_bytes())[sid]
                tile_width=512
            if not isinstance(model.RCNN_base,TiledBackbone):
                bounded(model,tile_width)
            evaluate_no_nms(loader,model,a.device,params)
            det=pickle.loads((dest/"detections.pkl").read_bytes())
            if a.verify_tiles:
                actual=det[sid]
                if actual.shape!=before.shape:
                    raise ValueError(f"Different original RPNSD proposal count {actual.shape} vs {before.shape}")
                delta=np.abs(actual-before).max(axis=0)
                result=dict(meeting=sid,frames=obs.shape[1],tile_width=tile_width,proposals=len(actual),
                            max_timing_difference_frames=float(max(delta[:2])),
                            max_timing_difference_seconds=float(max(delta[:2]))*0.01,max_probability_difference=float(delta[2]),
                            max_embedding_difference=float(delta[3:].max()),checkpoint_sha256=cksha)
                (a.out/"tile_verification.json").write_text(json.dumps(result,indent=2)+"\n")
                if not np.allclose(actual,before,rtol=2e-4,atol=2e-5):
                    raise ValueError(f"Tiled proposals diverged: {result}")
                return
            gold=references[sid]
            raw,out=postprocess_proposals(cluster_nms,sid,det,gold,dest)
            rec=dict(meeting=sid,checkpoint_sha256=cksha,original_audio_sha256=sha256_file(wav),
                     oracle_reference_sha256=sha256_file(a.reference),oracle_speakers=len({r[0] for r in gold}),
                     detections_sha256=sha256_file(dest/"detections.pkl"),original_postprocess_sha256=sha256_file(raw),
                     prediction_sha256=sha256_file(out),frames=int(obs.shape[1]),proposals=len(det[sid]),tile_width=tile_width)
            tmp=dest/"complete.tmp"
            tmp.write_text(json.dumps(rec,indent=2)+"\n")
            tmp.replace(proof)
            print(sid,rec["proposals"],flush=True)
    joined=a.out/"all.rttm"
    joined.write_bytes(b"".join((a.out/sid/"filtered.rttm").read_bytes() for sid in sorted(references)))
    with (a.out/"dscore.log").open("w") as log:
        subprocess.run([".venv/bin/python","vendor/dscore/score.py","-r",str(a.reference),"-s",str(joined),
                        "--collar","0","--n_digits","6"],check=True,stdout=log,stderr=subprocess.STDOUT)


if __name__=="__main__":
    main()
