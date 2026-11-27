"""Cross the two observed segmentation masks and embeddings in DiariZen's official VBx stage."""
from argparse import ArgumentParser
import hashlib
import inspect
import json
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import numpy as np
import torch
from diarizen.pipelines.inference import DiariZenPipeline
from pyannote.audio.core.task import Problem, Resolution, Specifications
from pyannote.audio.pipelines import clustering
from pyannote.audio.utils.signal import Binarize
from pyannote.core import SlidingWindow, SlidingWindowFeature
import toml


BASE = Path(__file__).resolve().parents[1]
ROOT = (BASE/".artifacts").resolve()


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def fingerprint(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def observe(model):
    folder = ROOT/"outputs"/(model+"-sox-crossover-cpu")
    meta = json.loads((folder/"recordings.json").read_bytes())
    checkpoint = ROOT/"models"/model
    cfg = toml.load(checkpoint/"config.toml")
    config = cfg["clustering"]["args"]
    assert config["method"] == "VBxClustering"
    source = Path(inspect.getsourcefile(clustering.VBxClustering))
    official = ROOT/"src/diarizen/pyannote-audio/pyannote/audio/pipelines/clustering.py"
    assert sha(source) == sha(official)
    assert not torch.cuda.is_available()
    torch.set_num_threads(2)
    cfg["inference"]["args"]["batch_size"] = 4
    with torch.serialization.safe_globals([Problem,Resolution,Specifications,torch.torch_version.TorchVersion]):
        pipe = DiariZenPipeline(checkpoint,str(ROOT/"models/embedding/pytorch_model.bin"),config_parse=cfg)
    engine = pipe.clustering
    assert isinstance(engine,clustering.VBxClustering)
    window = SlidingWindow(start=0.,duration=pipe._segmentation.duration,step=pipe._segmentation.step)
    score_root = ROOT/"outputs"/(model+"-vbx-render-control")
    score_root.mkdir(exist_ok=True)
    reference = folder/"reference.rttm"
    assert sha(reference)==meta["reference_sha256"]
    sides = ("primary","repeat")
    stages = {r["name"]:r for r in meta["stages"]}
    arrays = {}
    for index,side in enumerate(sides):
        arrays[side] = {}
        for name in ("filtered_segmentation","embeddings","hard_clusters","speaker_count","discrete_diarization"):
            file = folder/side/(name+".npz")
            assert sha(file) == stages[name]["archive_sha256"][index]
            with np.load(file) as contents:
                arrays[side][name] = contents["data"]
    results = {}
    native_vbx = clustering.cluster_vbx
    for mask_side in sides:
        mask = arrays[mask_side]["filtered_segmentation"]
        segments = SlidingWindowFeature(mask,window)
        count = pipe.speaker_count(segments,pipe._segmentation.model._receptive_field,warm_up=(0.,0.))
        count.data = np.minimum(count.data,pipe.max_speakers).astype(np.int8)
        np.testing.assert_array_equal(count.data,arrays[mask_side]["speaker_count"])
        for embedding_side in sides:
            embeddings = arrays[embedding_side]["embeddings"]
            _, chunk, slot = engine.filter_embeddings(embeddings,segments,min_frames_ratio=0.1)
            row = dict(train_slots=len(chunk),train_slot_sha256=fingerprint(np.column_stack((chunk,slot))))

            def observe_vbx(labels,features,phi,**kwargs):
                posterior,weights = native_vbx(labels,features,phi,**kwargs)
                row.update(ahc_speakers=len(np.unique(labels)),ahc_labels_sha256=fingerprint(labels),
                           vbx_retained=int(np.count_nonzero(weights>1e-7)),
                           vbx_weights=weights.tolist())
                return posterior,weights

            with patch.object(clustering,"cluster_vbx",observe_vbx):
                assignments,_,centroids = engine(embeddings,segments,min_clusters=config["min_speakers"],
                                                 max_clusters=config["max_speakers"])
            assignments[~np.any(mask,axis=1)] = -2
            row.update(centroids=len(centroids),active_speakers=len(np.unique(assignments[assignments>=0])),
                       assignments_sha256=fingerprint(assignments))
            if mask_side == embedding_side:
                assert np.array_equal(assignments,arrays[mask_side]["hard_clusters"])
                row["same_as_raw_run_assignments"] = True
            discrete,_ = pipe.reconstruct(segments,assignments,count)
            name = f"{mask_side}_mask_{embedding_side}_embeddings"
            hypothesis = score_root/(name+".rttm")
            annotation = Binarize(onset=.5,offset=.5,min_duration_on=0.,min_duration_off=0.)(discrete)
            annotation.uri = meta["uid"]
            payload = annotation.to_rttm().encode()
            if hypothesis.exists():
                assert hypothesis.read_bytes()==payload
            else:
                hypothesis.write_bytes(payload)
            scorer = ROOT/"src/diarizen/dscore/score.py"
            command = [sys.executable,str(scorer),"-r",str(reference),"-s",str(hypothesis),"--collar","0","--n_digits","15"]
            text = subprocess.check_output(command,text=True)
            (score_root/(name+"-dscore.txt")).write_text(text)
            overall, = [line for line in text.splitlines() if line.startswith("*** OVERALL ***")]
            der = float(overall.split()[3])
            if mask_side == embedding_side:
                np.testing.assert_array_equal(discrete.data,arrays[mask_side]["discrete_diarization"])
                captured = meta["reports"][sides.index(mask_side)]
                assert der==captured["DER"] and sha(hypothesis)==captured["crossover_hypothesis_sha256"]
            row.update(der_percent=der,rttm_sha256=sha(hypothesis),scorer_sha256=sha(scorer),command=command)
            results[name] = row
    receipt = dict(model=model,uid=meta["uid"],clustering_source_sha256=sha(source),config_sha256=sha(checkpoint/"config.toml"),
                   recorded_intermediates_sha256=sha(folder/"recordings.json"),raw_reports=meta["reports"],results=results,
                   scope="Single-recording controlled clustering, using features captured from actual raw inference. Crossed inputs are diagnostic.")
    out = BASE/"evidence/inputs"/(model+"-vbx-render-control.json")
    out.write_text(json.dumps(receipt,indent=2,allow_nan=False)+"\n")
    print(model,{k:(r["train_slots"],r["ahc_speakers"],r["vbx_retained"],r["active_speakers"]) for k,r in results.items()})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("model",choices=("diarizen","diarizen-v2"))
    observe(parser.parse_args().model)
