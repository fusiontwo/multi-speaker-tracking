"""Regenerate target-device waveforms, Kaldi features and labels for two saved MCA training runs."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

from evaluation.io import digest, iter_jsonl
from experiments.notsofar_device_kd import MANIFEST, OUT, SC, prepare


def replay(session_id, device, repeated, output):
    session, = (s for s in iter_jsonl(MANIFEST) if (s["dataset"],s["split"],s["session"]) == ("notsofar","test",session_id))
    recording, = (r for r in session["recordings"] if r["recording"] == device)
    root = OUT/"test"/session_id/device
    old = root/"adapted"
    prior = SC/"test"/session_id/device/"sc_prior.json"
    score_inputs = [json.loads((d/"complete.json").read_text()) for d in (old,repeated)]
    manifests = []
    source_audio = [digest(p) for p in recording["audio_paths"]]
    recipes = []
    for directory, evidence in zip((old,repeated),score_inputs,strict=True):
        path = directory/"feature_mixtures.jsonl"
        synth = directory.parent/"synthesis"
        report = json.loads((synth/"complete.json").read_text())
        if (digest(path) != evidence["files"]["feature_mixtures.jsonl"] or evidence["session"] != session_id
                or evidence["device"] != device or evidence["inputs"]["synthesis"] != digest(synth/"complete.json")
                or report["inputs"]["channels"] != source_audio):
            raise ValueError(f"Different source or training device: {directory}")
        recipe = {}
        for name in ("pool.json","recipes.jsonl.gz","rendered.jsonl.gz"):
            file = synth/name
            if digest(file) != report["files"][name]:
                raise ValueError(f"Changed synthesis asset: {file}")
            with (gzip.open(file, "rb") if name.endswith(".gz") else file.open("rb")) as stream:
                recipe[name] = hashlib.file_digest(stream,"sha256").hexdigest()
        recipes.append(recipe)
        manifests.append({r["mixture_id"]:r for r in iter_jsonl(path)})
    if recipes[0] != recipes[1]:
        raise ValueError("Different source pools, acoustic recipes or rendered waveform hashes")
    with tempfile.TemporaryDirectory(dir=".runtime",prefix="mca-input-check-") as temp:
        work=Path(temp)
        front, corpus = work/"front",work/"corpus"
        corpus.mkdir()
        subprocess.run([sys.executable,"-m","baselines.mca_dcf_ds.kaldi_features","--dataset","notsofar","--session",session_id,
                        "--recording",device,"--channel","0","--prior",str(prior),"--output",str(front),
                        "--fbank-frame-shift-ms","10"],check=True)
        sizes = prepare(session,recording,root,front,corpus)
        checked = {}
        for row in iter_jsonl(corpus/"mixtures.jsonl"):
            idx = row["mixture_id"]
            folder = corpus/f"{idx:05d}"
            measured = {k:row[k] for k in ("features_sha256","metadata_sha256","frames","training_windows")}
            if (idx in checked or digest(folder/"features.npz") != measured["features_sha256"]
                    or digest(folder/"metadata.json") != measured["metadata_sha256"]):
                raise ValueError(f"Changed regenerated mixture {idx}")
            if any(any(m[idx][k] != v for k,v in measured.items()) for m in manifests):
                raise ValueError(f"Regenerated Kaldi features, labels or roster differ at {idx}")
            checked[idx] = measured
        if any(set(m)!=set(checked) for m in manifests) or len(checked) != sizes["completed_mixtures"]:
            raise ValueError("Incomplete native training corpus")
        front_sha = digest(front/"features.npz")
    posteriors = []
    for directory, evidence in zip((old,repeated),score_inputs,strict=True):
        path = directory/"posterior.npz"
        if digest(path) != evidence["files"]["posterior.npz"]:
            raise ValueError("Changed original channel-zero posterior")
        with np.load(path) as f:
            posteriors.append({k:f[k] for k in ("probabilities","starts","coverage","slots")})
    a,b=posteriors
    if any(not np.array_equal(a[k],b[k]) for k in ("starts","coverage","slots")):
        raise ValueError("Posterior clocks or speakers differ")
    x,y=a["probabilities"],b["probabilities"]
    result=dict(session=session_id,device=device,mixtures=len(checked),windows=sizes["training_windows"],
                original_audio_sha256=source_audio, native_synthesis_receipts=[r["inputs"]["synthesis"] for r in score_inputs],
                synthesis_contents_sha256=recipes[0],
                enrollment_sha256=digest(prior), frontend_sha256=front_sha, checked=checked,
                training_receipts=[digest(d/"complete.json") for d in (old,repeated)],
                teachers=[r["inputs"]["teacher"] for r in score_inputs], retained=[r["kept_inference_checkpoint"] for r in score_inputs],
                posterior_shape=list(x.shape), different_binary_decisions=int(np.count_nonzero((x>.5)!=(y>.5))),
                posterior_max_abs=float(np.max(np.abs(x-y))))
    with output.open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("session")
    p.add_argument("device")
    p.add_argument("repeated",type=Path)
    p.add_argument("output",type=Path)
    args = p.parse_args()
    replay(args.session,args.device,args.repeated,args.output)
