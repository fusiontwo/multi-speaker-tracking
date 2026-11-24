"""Restore the three additional publication-era LS-EEND domain networks and score the LDC evaluation excerpt."""
import argparse
import json
from pathlib import Path
import re

import numpy as np
import requests
import soundfile as sf
import torch
from scipy.signal import resample_poly

from common.file_hash import sha256_file as digest
from scripts.replay_ls_eend_native import PAPER_RELEASE, native_components, native_score
from scripts.replay_ls_eend_paper_test import write_prediction
from scripts.restore_inference_cache import verified_copy


def score_excerpt(model, cfg, scorer, sample, work):
    from datasets.diarization_dataset_on_the_fly import KaldiDiarizationDataset

    manifest = json.loads((sample/"sources.json").read_text())["evaluation"]
    src = sample/"evaluation/LDC2022S14.flac"
    ref = sample/"evaluation/LDC2022S14.rttm"
    for path, key in ((src,"Audio Sample (FLAC)"), (ref,"RTTM Sample (TXT)")):
        if digest(path) != manifest[key]["sha256"]:
            raise ValueError(f"Changed LDC sample {path}")
    audio, rate = sf.read(src, dtype="float32")
    if rate != 16000 or audio.ndim != 1:
        raise ValueError("Expected 16-kHz mono source")
    duration = len(audio)/rate
    sid = "DH_EVAL_0002"
    blind, scored, hyp = [work/name for name in ("audio_only","scoring","hyp")]
    for path in (blind, scored, hyp):
        path.mkdir()
    wav = (work/(sid+".wav")).resolve()
    sf.write(wav, resample_poly(audio,1,2), 8000, subtype="PCM_16")
    for directory in (blind, scored):
        (directory/"wav.scp").write_text(f"{sid} {wav}\n")
        (directory/"reco2dur").write_text(f"{sid} {duration:.9f}\n")
    (blind/"utt2spk").touch()
    d = cfg["data"]
    ds = KaldiDiarizationDataset(str(blind),data_type="val",chunk_size=d["val_chunk_size"],chunk_step=d["val_chunk_step"],
        context_size=d["context_recp"],input_transform=d["feat_type"],frame_size=d["feat"]["win_length"],
        frame_shift=d["feat"]["hop_length"],subsampling=d["subsampling"],rate=d["feat"]["sample_rate"],
        label_delay=d["label_delay"],n_speakers=d["num_speakers"],use_last_samples=d["use_last_samples"],shuffle=False)
    ds.data.segments, ds.data.utt2spk = {sid:[]}, {}
    feat, empty, returned = ds[(0,23)]
    if returned != sid or len(ds) != 1 or empty.shape[1] or d["label_delay"] != 0:
        raise ValueError("Unexpected feature/target geometry")
    with torch.inference_mode():
        logits = model.test([feat],[len(feat)],d["max_speakers"]+2)[0][0]
        post = 1/(1+np.exp(-logits[:,1:-1].numpy()))
    write_prediction(hyp/(sid+".h5"), post)
    segments, speakers = [], []
    for i,line in enumerate(ref.read_text().splitlines()):
        fields = line.split()
        start, end = float(fields[3]), float(fields[3])+float(fields[4])
        if fields[:3] != ["SPEAKER",sid,"1"] or not 0 <= start < end <= duration:
            raise ValueError("Evaluation reference does not fit the distributed excerpt")
        uid = f"{sid}-{i:06d}"
        segments.append(f"{uid} {sid} {start:.6f} {end:.6f}\n")
        speakers.append(f"{uid} {fields[7]}\n")
    (scored/"segments").write_text("".join(segments))
    (scored/"utt2spk").write_text("".join(speakers))
    return dict(recording=sid, duration_seconds=duration, model_input_sha256=digest(wav),
                original_audio_sha256=digest(src), reference_sha256=digest(ref), reference_segments=len(segments),
                posterior_sha256=digest(hyp/(sid+".h5")), posterior_shape=list(post.shape),
                complete_evaluation_split=False, scorer=native_score(scored,hyp,cfg,scorer),
                scope="Official LDC2022S14 catalog excerpt, complete excerpt time span, blind audio-only inference; challenge UEM and full split unavailable.")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("paper_repo","ldc_samples","output"):
        p.add_argument(arg,type=Path)
    a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False)
    readme = a.paper_repo/"LS-EEND/README.md"
    urls = dict(re.findall(r"\[([\w-]+\.ckpt)\]\(https://drive.google.com/file/d/([^/]+)",readme.read_text()))
    files = json.loads(Path("docs/reproduction/checkpoint_files.json").read_text())["ls_eend"]
    result = dict(revision=PAPER_RELEASE, readme_sha256=digest(readme), torch=torch.__version__, networks={})
    with requests.Session() as session:
        for domain, short in (("callhome","ch"),("dihard2","dih2"),("dihard3","dih3")):
            name = short+".ckpt"
            path = Path("checkpoints/ls_eend")/name
            sha, = [r["sha256"] for r in files if r["path"]==str(path)]
            url = "https://drive.usercontent.google.com/download?export=download&confirm=t&id="+urls[name]
            verified_copy(url,path,sha,session,google=True)
            _, scorer, scorer_path, cfg_path, cfg, d, ck, model = native_components(23,a.paper_repo,domain)
            result["networks"][domain] = dict(url=url, checkpoint_sha256=digest(ck), bytes=ck.stat().st_size,
                    config_sha256=digest(cfg_path), max_speakers=d["max_speakers"], tensors=len(model.state_dict()),
                    scorer_sha256=digest(scorer_path))
            if domain=="dihard3":
                result["ldc_evaluation_excerpt"]=score_excerpt(model,cfg,scorer,a.ldc_samples,a.output)
            del model
    (a.output/"score.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__ == "__main__":
    main()
