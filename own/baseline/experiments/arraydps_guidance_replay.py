"""Observe the effective ArrayDPS loss passed to autograd on one locked meeting excerpt."""
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import soundfile as sf
import torch

from baselines.arraydps import run as adapter
from evaluation.io import digest

CASE = Path("results/metrics/four_model_validation/arraydps/case_18")
OUT = Path("results/metrics/qualification_recheck/arraydps")


def without_peak_timestamp(path):
    """libsndfile writes a creation timestamp in the 32-bit float WAV PEAK chunk."""
    data = bytearray(path.read_bytes())
    if data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise ValueError("Expected RIFF WAVE")
    offset = 12
    while offset + 8 <= len(data):
        size = int.from_bytes(data[offset+4:offset+8], "little")
        if offset+8+size > len(data):
            raise ValueError("Truncated WAV")
        if data[offset:offset+4] == b"PEAK":
            if size < 8:
                raise ValueError("Malformed PEAK chunk")
            data[offset+12:offset+16] = bytes(4)
        offset += 8 + size + size % 2
    return data


def main():
    command = json.loads((CASE / "command.json").read_text())
    original_output = CASE / "separator"
    if command[:3] != [".venv-gpu/bin/python", "-m", "baselines.arraydps.run"] or command[-2:] != ["--output", str(original_output)]:
        raise ValueError("The archived command changed")
    original = json.loads((original_output / "run.json").read_text())
    if original["steps"] != 400 or not original["deterministic_backend"] or original["recipe"] != "official_code":
        raise ValueError("Expected the frozen deterministic 400-step release")
    grad = torch.autograd.grad
    rows = []

    def observe(*args, **kwargs):
        frame = sys._getframe(1)
        result = grad(*args, **kwargs)
        if frame.f_globals.get("__name__") == "arraydps_upstream_compat" and frame.f_code.co_name == "get_score_rec_guidance":
            local = frame.f_locals
            sampler = local["self"]
            loss = kwargs["outputs"]
            if loss is not local["loss"] or loss.numel() != 1:
                raise ValueError("Unexpected upstream guidance graph")
            ref_active = local["step"] < sampler.ref_loss_max_step and float(local["snr"].detach()) < sampler.ref_loss_snr_threshold
            all_mics = float(local["loss_all_channels"].detach())
            reference = float(local["loss_ref_channel"].detach())
            effective = float(loss.detach())
            expected = all_mics + (sampler.ref_loss_weight * reference if ref_active else 0.)
            if not math.isclose(expected, effective, rel_tol=1e-6, abs_tol=1e-12):
                raise ValueError("Recorded terms do not reconstruct the scalar supplied to autograd")
            grad_norm = float(torch.linalg.vector_norm(result[0].detach()))
            if not math.isfinite(grad_norm) or grad_norm <= 0:
                raise ValueError("Nonfinite or zero guidance gradient")
            rows.append(dict(step=int(local["step"]),evaluation="corrector" if rows and rows[-1]["step"]==local["step"] else "predictor",
                sigma=float(local["t_i"].detach()), fixed_iva_filter=local["G_conj"] is not None,
                reference_active=ref_active, reference_snr_db=float(local["snr"].detach()), all_mic_sse=all_mics,
                reference_sse=reference, effective_guidance_loss=effective,input_gradient_l2=grad_norm))
        return result

    with TemporaryDirectory(dir="/dev/shm",prefix="arraydps_guidance_") as tmp:
        dest = Path(tmp)
        args = [command[2], *command[3:-1], str(dest)]
        if original.get("adapter_version", 1) < 3 or original.get("prior_parameter_graph") == "legacy_frozen":
            args.insert(1, "--legacy-frozen-prior")
        with patch.object(sys, "argv", args), patch.object(torch.autograd, "grad", observe):
            adapter.main()
        new = json.loads((dest/"run.json").read_text())
        assert new["checkpoint_sha256"] == original["checkpoint_sha256"]
        assert new["measurements"][0]["seed"] == original["measurements"][0]["seed"]
        hashes = {}
        for role in ["reference", "virtual"]:
            for i in range(2):
                name=f"trial0_{role}_s{i}.wav"
                a, rate_a = sf.read(original_output/name, dtype="float32")
                b, rate_b = sf.read(dest/name, dtype="float32")
                if rate_a != rate_b or rate_a != 8000 or not np.array_equal(a,b):
                    raise ValueError(f"Archived PCM differs at {name}; max error {np.max(np.abs(a-b))}")
                if without_peak_timestamp(dest/name) != without_peak_timestamp(original_output/name):
                    raise ValueError(f"Non-timestamp WAV content differs at {name}")
                hashes[name] = dict(pcm_float32_le_sha256=hashlib.sha256(a.astype("<f4").tobytes()).hexdigest(),
                                    samples=len(a),max_abs_sample_difference=0.,archived_wav_sha256=digest(original_output/name))
    if Counter(r["step"] for r in rows) != Counter([i for i in range(399) for _ in range(2)] + [399]):
        raise ValueError("Unexpected evaluations per step")
    if any(r["fixed_iva_filter"] != (r["step"] < 100) for r in rows):
        raise ValueError("Filter schedule differs from executable")
    predictors=[r for r in rows if r["evaluation"]=="predictor"]
    if len(predictors)!=400: raise ValueError("Invalid predictor/corrector ordering")
    summary=dict(source=digest(__file__),original_command_sha256=digest(CASE/"command.json"),original_run_sha256=digest(original_output/"run.json"),
        weight=original["checkpoint_sha256"],session=new["session"],start_s=new["start"],duration_s=new["duration"],
        selection="first NOTSOFAR case in the original 36-crop roster",source_count="two, oracle",seed=new["measurements"][0]["seed"],
        filters_fixed=sum(r["fixed_iva_filter"] for r in rows),reference_active=sum(r["reference_active"] for r in rows),
        guidance_evaluations=len(rows),predictor_steps=len(predictors),positive_finite_input_gradients=len(rows),
        all_mic_step_increases=sum(b["all_mic_sse"]>a["all_mic_sse"] for a,b in zip(predictors,predictors[1:])),
        first=predictors[0],last=predictors[-1],waveform_comparison=hashes,
        scope="The data term is observed at each denoised estimate on padded input. Its value excludes the prior. The all-microphone term and gated joint term have different definitions.")
    OUT.mkdir(exist_ok=True, parents=True)
    outputs={"guidance.jsonl":"".join(json.dumps(r)+"\n" for r in rows),"summary.json":json.dumps(summary,indent=2)+"\n"}
    for name,data in outputs.items():
        f=OUT/name
        if f.exists() and f.read_text()!=data:raise ValueError("Use a fresh results directory for a changed run")
    for name,data in outputs.items():
        f=OUT/name
        if not f.exists(): f.write_text(data)
    print(json.dumps(summary,indent=2))

if __name__ == "__main__":
    main()
