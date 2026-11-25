"""Run the released AMI batch model and its frame-domain DER scorer on all 16 headset mixtures."""
import argparse
from collections import defaultdict
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import h5py
import hyperpyyaml
import numpy as np
from scipy.signal import resample_poly
import soundfile as sf
import torch

from baselines.ls_eend.ami import AMI_SHA256
from baselines.ls_eend.run import UPSTREAM
from evaluation.io import digest
from evaluation.rebuild.benchmark import registered_ids


def write_ami_8khz(path, audio):
    # Regenerate each run independently. Previous snapshots can share immutable WAV inodes.
    with TemporaryDirectory(dir=path.parent) as work:
        fresh = Path(work) / path.name
        sf.write(fresh, resample_poly(audio, 1, 2), 8000, subtype="PCM_16")
        fresh.replace(path)


def native_score(data, hyp, config, scorer):
    from pyannote.metrics.diarization import DiarizationErrorRate
    config["data"]["val_data_dir"] = str(data)
    metric = DiarizationErrorRate(collar=0, skip_overlap=False)
    scorer.gen_ref(config, str(hyp), metric, threshold=.5, median=1)
    return dict(DER=float(abs(metric)), components={k:float(v) for k,v in metric.accumulated_.items()},
                recordings=len(metric.results_))


PAPER_RELEASE = "bd71ab5197eb584552ea05c99d2a3e4fc902f079"


def native_components(seed=2026, paper_repo=None, domain="ami"):
    source = UPSTREAM if paper_repo is None else paper_repo.resolve() / "LS-EEND"
    sys.path.insert(0, str(source))
    if paper_repo is None:
        import streaming_infer_dia as release
    else:
        revision = subprocess.check_output(["git", "-C", paper_repo, "rev-parse", "HEAD"], text=True).strip()
        if revision != PAPER_RELEASE or torch.__version__.split("+")[0] != "1.13.0":
            raise ValueError("Publication-era replay requires the August 2025 release and its pinned torch 1.13.0")
        subprocess.run(["git", "-C", paper_repo, "diff", "--quiet", "HEAD", "--", "LS-EEND"], check=True)
        from nnet.model import onl_conformer_retention_enc_1dcnn_tfm_retention_enc_linear_non_autoreg_pos_enc_l2norm_emb_loss_mask as release
    path=source/"metrics.py"
    spec=importlib.util.spec_from_file_location("ls_eend_metrics",path)
    scorer=importlib.util.module_from_spec(spec); spec.loader.exec_module(scorer)
    cfgfile=source/f"conf/spk_onl_conformer_retention_enc_dec_nonautoreg_{domain}_infer.yaml"
    cfg=hyperpyyaml.load_hyperpyyaml(cfgfile.read_text()); data=cfg["data"]
    short = {"ami":"ami", "callhome":"ch", "dihard2":"dih2", "dihard3":"dih3"}[domain]
    ck=Path(f"checkpoints/ls_eend/{short}.ckpt")
    files = json.loads(Path("docs/reproduction/checkpoint_files.json").read_text())["ls_eend"]
    expected, = [r["sha256"] for r in files if r["path"] == str(ck)]
    if digest(ck) != expected or (domain == "ami" and expected != AMI_SHA256):
        raise ValueError(f"Wrong LS-EEND weights for {domain}")
    torch.set_num_threads(2); torch.manual_seed(seed)
    if paper_repo is None:
        with torch.serialization.safe_globals([defaultdict,float]):
            state=torch.load(ck,map_location="cpu")
    else:
        # PyTorch 1.13 predates safe_globals. The official file digest was checked above.
        state=torch.load(ck,map_location="cpu")
    state = {k.removeprefix("model."): v for k, v in state.get("state_dict", state).items()}
    if paper_repo is None:
        state = {k.replace("dec.attractor_decoder.layers.","dec.layers."): v for k,v in state.items()}
    model=release.OnlineConformerRetentionDADiarization(n_speakers=data["num_speakers"],
          in_size=(2*data["context_recp"]+1)*data["feat"]["n_mels"], **cfg["model"]["params"]).eval()
    model.load_state_dict(state,strict=True)
    return release, scorer, path, cfgfile, cfg, data, ck, model


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path); p.add_argument("work",type=Path)
    args=p.parse_args(); args.output.mkdir(exist_ok=True,parents=True); args.work.mkdir(exist_ok=True,parents=True)
    release, scorer, path, cfgfile, cfg, data, ck, model = native_components()
    rows={}; scp=[]; durations=[]; hyp=args.work/"hyp"; hyp.mkdir(exist_ok=True)
    ids=sorted(registered_ids("ami")); assert len(ids)==16
    for sid in ids:
        src=Path("data_external/ami_ihm")/(sid+".flac"); audio,sr=sf.read(src,dtype="float32")
        if (sr,audio.ndim)!=(16000,1): raise ValueError("Wrong original headset format")
        wav=args.work/(sid+".wav")
        write_ami_8khz(wav, audio)
        scp.append(f"{sid} {wav.resolve()}\n"); durations.append(f"{sid} {sf.info(wav).duration:.9f}\n")
        stream=json.loads((args.output.parent/"ls"/(sid+".json")).read_text())
        if digest(wav)!=stream["wav_8k_sha256"]: raise ValueError("Batch/stream input mismatch")
        outfile=hyp/(sid+".h5")
        if not outfile.exists():
            feat=release.extract_fbank(str(wav),data["context_recp"],data["feat"]["win_length"],data["feat"]["hop_length"],data["feat_type"],data["subsampling"])
            with torch.inference_mode():
                pred=model.test([feat],[len(feat)],max_nspks=data["max_speakers"]+2)[0][0][:,1:].sigmoid().cpu().numpy()
            tmp=outfile.with_suffix(".tmp")
            with h5py.File(tmp,"w") as f:f.create_dataset("T_hat",data=pred)
            tmp.replace(outfile)
        with h5py.File(outfile) as f: pred=f["T_hat"][:]
        binary=np.zeros(pred.shape,dtype=bool)
        for segment in stream["segments"]:
            slot=int(segment["speaker"].rsplit("_",1)[1])
            binary[round(segment["start"]*10):round(segment["end"]*10),slot]=True
        rows[sid]=dict(input_sha256=digest(src),wav8k_sha256=digest(wav),batch_h5_sha256=digest(outfile),
            streaming_json_sha256=digest(args.output.parent/"ls"/(sid+".json")),frames=len(pred),
            batch_stream_binary_disagreements=int(np.count_nonzero(binary!=(pred>.5))))
        print(sid,rows[sid],flush=True)
    sources={"diarizen":Path("../../motivation_exp/runs/20261105_adversarial/third_party/DiariZen/recipes/diar_ssl/data/AMI_AliMeeting_AISHELL4/test/AMI/rttm"),
             "only_words":Path("results/metrics/beyond_der_ami/references/only_words/rttms/test")}
    scores={}
    for tag,source in sources.items():
        refs=defaultdict(list)
        files=[source] if source.is_file() else sorted(source.glob("*.rttm"))
        for rttm in files:
            for line in rttm.read_text().splitlines():
                f=line.split()
                if f and f[0]=="SPEAKER":refs[f[1]].append((float(f[3]),float(f[4]),f[7]))
        if set(refs)!=set(ids):raise ValueError("Reference roster changed")
        directory=args.work/tag;directory.mkdir(exist_ok=True)
        seg=[];spk=[]
        for sid in ids:
            for i,(start,length,who) in enumerate(refs[sid]):
                utt=f"{sid}-{i:05d}";seg.append(f"{utt} {sid} {start:.6f} {start+length:.6f}\n");spk.append(f"{utt} {who}\n")
        for name,lines in [("wav.scp",scp),("reco2dur",durations),("segments",seg),("utt2spk",spk)]:
            (directory/name).write_text("".join(lines))
        scores[tag]=dict(**native_score(directory,hyp,cfg,scorer),references={str(f):digest(f) for f in files})
    report=dict(scores=scores,sessions=rows,checkpoint_sha256=digest(ck),native_scorer_sha256=digest(path),config_sha256=digest(cfgfile),
                scope="Full original AMI headset test, official batch forward and frame-quantized metric, two labelled candidate reference sources. Estimated SAD and original 0-collar/no-median condition.")
    (args.output/"scores.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":main()
