"""Separate the contributions of SoX PCM and the filtered mask to native speaker embeddings."""
from argparse import ArgumentParser
import hashlib
import json
from pathlib import Path

import numpy as np
import toml
import torch
import torchaudio
from diarizen.pipelines.inference import DiariZenPipeline
from pyannote.audio.core.task import Problem, Resolution, Specifications
from pyannote.core import SlidingWindow, SlidingWindowFeature


BASE = Path(__file__).resolve().parents[1]
ROOT = (BASE/".artifacts").resolve()


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def compare(left,right):
    finite = np.isfinite(left) & np.isfinite(right)
    return dict(finite_values=int(finite.sum()), changed_finite=int(np.count_nonzero(left[finite]!=right[finite])),
                changed_validity=int(np.count_nonzero(np.isfinite(left)!=np.isfinite(right))),
                max_abs_change=float(np.max(np.abs(left[finite]-right[finite]),initial=0.)))


def main(model):
    torch.set_num_threads(2)
    assert not torch.cuda.is_available()
    folder = ROOT/"outputs"/(model+"-sox-crossover-cpu")
    info = json.loads((folder/"recordings.json").read_bytes())
    sides = ("primary","repeat")
    arrays = {}
    audios = dict(primary=ROOT/"outputs"/(model+"-aishell4-sox")/(info["uid"]+".flac"),
                  repeat=ROOT/"outputs"/(model+"-independent-aishell4")/(info["uid"]+".flac"))
    for index,side in enumerate(sides):
        assert sha(audios[side]) == info["reports"][index]["waveform_sha256"]
        for key in ("filtered_segmentation","embeddings"):
            file = folder/side/(key+".npz")
            stage, = [v for v in info["stages"] if v["name"]==key]
            assert sha(file)==stage["archive_sha256"][index]
            with np.load(file) as store:
                arrays[side,key] = store["data"]
    mask_changes = np.any(arrays["primary","filtered_segmentation"]!=arrays["repeat","filtered_segmentation"],axis=(1,2))
    selected = dict(first_changed_mask=int(np.flatnonzero(mask_changes)[0]),first_identical_mask=int(np.flatnonzero(~mask_changes)[0]))
    checkpoint = ROOT/"models"/model
    cfg = toml.load(checkpoint/"config.toml")
    cfg["inference"]["args"]["batch_size"] = 4
    with torch.serialization.safe_globals([Problem,Resolution,Specifications,torch.torch_version.TorchVersion]):
        pipe = DiariZenPipeline(checkpoint,str(ROOT/"models/embedding/pytorch_model.bin"),config_parse=cfg)
    seconds,step = pipe._segmentation.duration,pipe._segmentation.step
    checks = {}
    for description,chunk in selected.items():
        outputs = {}
        hashes = {}
        for wave_side,path in audios.items():
            wave,rate = torchaudio.load(str(path),frame_offset=round(chunk*step*16000),num_frames=round(seconds*16000))
            assert rate==16000 and wave.shape==(1,round(seconds*rate))
            for mask_side in sides:
                mask = arrays[mask_side,"filtered_segmentation"][chunk:chunk+1]
                features = SlidingWindowFeature(mask,SlidingWindow(start=0.,duration=seconds,step=step))
                result = pipe.get_embeddings(dict(waveform=wave,sample_rate=rate),features,
                                             exclude_overlap=pipe.embedding_exclude_overlap)
                if wave_side==mask_side:
                    np.testing.assert_array_equal(result,arrays[wave_side,"embeddings"][chunk:chunk+1])
                outputs[wave_side,mask_side] = result
                hashes[f"{wave_side}_pcm_{mask_side}_mask"] = hashlib.sha256(result.tobytes()).hexdigest()
        checks[description] = dict(chunk=chunk,start_seconds=chunk*step,embedding_hashes=hashes,source_diagonals_exact=True,
            mask_changes=int(np.count_nonzero(arrays["primary","filtered_segmentation"][chunk]!=arrays["repeat","filtered_segmentation"][chunk])),
            fixed_pcm={s:compare(outputs[s,"primary"],outputs[s,"repeat"]) for s in sides},
            fixed_mask={s:compare(outputs["primary",s],outputs["repeat",s]) for s in sides})
    report = dict(model=model,uid=info["uid"],source_receipt_sha256=sha(folder/"recordings.json"),checks=checks,
                  scope="First differing and first identical masks in recording order. Effects refer to these full native embedding batches.")
    (BASE/"evidence/inputs"/(model+"-embedding-render-control.json")).write_text(json.dumps(report,indent=2)+"\n")
    print([(label,r["fixed_pcm"]["primary"],r["fixed_mask"]["primary"]) for label,r in checks.items()])


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("model",choices=("diarizen","diarizen-v2"))
    main(parser.parse_args().model)
