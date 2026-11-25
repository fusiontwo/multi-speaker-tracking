"""Run the released network and reference-channel scorer on paired array geometry controls."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import soundfile as sf
import torch

from common.file_hash import sha256_file


def evaluate(source, original, corrected, proof):
    sys.path.insert(0,str(source.resolve()))
    from pact.inference import encode_azimuth, load_model
    from src.training.external_baseline_common import reference_channel_paper_metrics

    checkpoint = source/"checkpoints/spatex_variable.pt"
    config = source/"configs/spatex_variable.json"
    model = load_model(config, checkpoint).eval()
    scores = []
    for mics in (9,10):
        name = f"unmatched_{mics}mic"
        original_root = original/"seg_2s"/name
        control = {}
        for path in sorted((original_root/"meta").glob("*.json")):
            kind = json.loads(path.read_text())["geometry_type"]
            control.setdefault(kind,path.stem)
            if len(control) == 2:
                break
        if set(control) != {"sparse","random"}:
            raise ValueError("Expected both original geometries")
        for kind, sid in control.items():
            arms = []
            for root in (original_root,corrected/"seg_2s"/name):
                path = root/"meta"/(sid+".json")
                meta = json.loads(path.read_text())
                mix, target = [root/subdir/(sid+".wav") for subdir in ("mixture","target")]
                waves = []
                for wave in (mix,target):
                    x, rate = sf.read(wave,dtype="float32",always_2d=True)
                    if rate != 8000 or x.shape != (16000,mics):
                        raise ValueError(f"Unexpected shape or rate in {wave}")
                    waves.append(torch.from_numpy(x.T)[None])
                mixed, clean = waves
                clue = encode_azimuth([meta["azim_deg"]],model.azim_embedding[0][0].in_features,model.inference_azimuth_alpha)
                xyz = torch.tensor([meta["mic_xyz"]],dtype=torch.float32)
                with torch.inference_mode():
                    output = model(mixed,azim_vec=clue,mic_mask=torch.ones(1,mics),mic_xyz=xyz)
                    metrics = reference_channel_paper_metrics(mixed,output,clean)
                arms.append(dict(sample_seed=meta["sample_seed"], azimuth=meta["azim_deg"],
                                 metadata_sha256=sha256_file(path), mixture_sha256=sha256_file(mix),
                                 target_sha256=sha256_file(target), output_float32_sha256=hashlib.sha256(
                                     output.contiguous().cpu().numpy().astype("<f4",copy=False).tobytes()).hexdigest(),
                                 reference_SI_SNRi_db=metrics["reference_scale_invariant_signal_noise_ratio_i"][0]))
            a,b=arms
            if a["sample_seed"] != b["sample_seed"] or a["azimuth"] != b["azimuth"]:
                raise ValueError("Room draw or clue changed")
            if (kind == "sparse" and a != b) or (kind == "random" and a["mixture_sha256"] == b["mixture_sha256"]):
                raise ValueError("Unexpected acoustic control outcome")
            scores.append(dict(microphones=mics,geometry=kind,scene=sid,before=a,after=b))
    result = dict(checkpoint_sha256=sha256_file(checkpoint),config_sha256=sha256_file(config),
                  scorer_sha256=sha256_file(source/"src/training/external_baseline_common.py"),
                  selection="first original scene index of each geometry for each microphone count",
                  device="cpu",batch=1,torch=str(torch.__version__),rows=scores)
    with proof.open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("source","original","corrected","proof"):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    evaluate(a.source,a.original,a.corrected,a.proof)
