"""Exercise the author's multichannel training entry point on an original training recording."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np
import soundfile as sf
import toml
import torch

from evaluation.io import digest
from baselines.diarizen import audio_compat  # noqa: F401 - install the pyannote fork's audio compatibility

SOURCE = "844f5555b0a98acd0931511fc641a8c5b8ba92c7"
INIT = "2f65bc7772c92f90b6ff2ef1d7bdd068584828ed4578e6e48754380220aae979"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "initializer", "manifest", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    a = p.parse_args()
    actual = subprocess.check_output(
        ["git", "-C", a.source, "rev-parse", "HEAD"], text=True
    ).strip()
    if actual != SOURCE or digest(a.initializer) != INIT:
        raise ValueError("Expected pinned DiariZen recipe and mono BASE initializer")
    recipe = a.source.resolve() / "recipes/diar_ssl_mc"
    sys.path[:0] = [
        str(recipe),
        str(a.source.resolve()),
        str(a.source.resolve() / "pyannote-audio"),
    ]
    from accelerate import Accelerator
    from accelerate.utils import set_seed
    from dataset import DiarizationDataset, _collate_fn
    from diarizen.ckpt_utils import average_ckpt
    from diarizen.models.eend.model_wavlm_conformer_mc import Model
    from trainer_dual_opt import Trainer

    config = toml.load(recipe / "conf/channel_att_hidden_256_ft_base_8sec.toml")
    set_seed(config["meta"]["seed"])
    accel = Accelerator(cpu=a.device == "cpu")
    with a.manifest.open() as f:
        rows = (json.loads(line) for line in f)
        rec = next(
            r
            for r in rows
            if r["dataset"] == "notsofar"
            and r["split"] == "train"
            and r["session"] == "MTG_30830"
        )
    array = next(v for v in rec["recordings"] if v["recording"] == "mc_plaza_0")
    paths = [Path(f) for f in array["audio_paths"]]
    if len(paths) != 7 or array["sample_rate"] != 16000:
        raise ValueError("Expected the seven original synchronized train microphones")
    model = Model(**config["model"]["args"])
    src = torch.load(a.initializer, map_location="cpu")
    missing = sorted(set(model.state_dict()) - set(src))
    unexpected = sorted(set(src) - set(model.state_dict()))
    average_ckpt(str(a.initializer), model)
    loaded = model.state_dict()
    restored = [k for k in src if k in loaded and torch.equal(src[k], loaded[k])]
    if set(restored) != (set(loaded) & set(src)):
        raise ValueError("Native initialization changed a shared tensor")
    del src, loaded
    model.to(accel.device)
    # Use the exact training_step and its two optimizers, without experiment-wide logging/DDP.
    trainer = Trainer.__new__(Trainer)
    trainer.model = trainer.unwrap_model = model
    trainer.accelerator = accel
    trainer.optimizer_small = torch.optim.AdamW(
        model.wavlm_model.parameters(), **config["optimizer_small"]["args"]
    )
    trainer.optimizer_big = torch.optim.AdamW(
        model.non_wavlm_parameters(), **config["optimizer_big"]["args"]
    )
    trainer.grad_history = []
    for key in ("gradient_percentile", "gradient_history_size"):
        setattr(trainer, key, config["trainer"]["args"][key])
    first_fusion = next(model.channel_fusions.parameters())
    before = first_fusion.detach().clone()
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        inputs = []
        for f in paths:
            x, sr = sf.read(f, frames=40 * 16000, dtype="float32")
            if sr != 16000 or x.shape != (40 * 16000,):
                raise ValueError(f)
            inputs.append(x)
        sf.write(base / "train.wav", np.stack(inputs, axis=1), 16000, subtype="FLOAT")
        (base / "wav.scp").write_text(f"train {base / 'train.wav'}\n")
        (base / "uem").write_text("train 1 0 40\n")
        (base / "rttm").write_text(
            "".join(
                f"SPEAKER train 1 {v['start']:.6f} {v['duration']:.6f} <NA> <NA> {v['speaker']} <NA> <NA>\n"
                for v in rec["utterances"]
                if v["start"] < 40
            )
        )
        nf, rf, step = model.get_rf_info
        args = dict(config["train_dataset"]["args"])
        args.update(
            scp_file=str(base / "wav.scp"),
            rttm_file=str(base / "rttm"),
            uem_file=str(base / "uem"),
        )
        dataset = DiarizationDataset(
            **args, model_num_frames=nf, model_rf_duration=rf, model_rf_step=step
        )
        model.train()
        losses = []
        start = time.perf_counter()
        training_windows = []
        for i in range(len(dataset)):
            batch = _collate_fn([dataset[i]], max_speakers_per_chunk=4)
            active_frames = int((batch["ts"].sum(dim=-1) > 0).sum())
            if active_frames == 0:
                continue
            training_windows.append(dict(index=i, active_frames=active_frames))
            for k in ("xs", "ts"):
                batch[k] = batch[k].to(accel.device)
            loss = trainer.training_step(batch, i)["Loss"].item()
            if not np.isfinite(loss):
                raise ValueError("Nonfinite original training loss")
            losses.append(loss)
            if len(losses) == 2:
                break
        if len(losses) != 2:
            raise ValueError("Expected two training windows with speaker activity")
        model.eval()
        with torch.inference_mode():
            scores, attention = model(batch["xs"])
        if not torch.isfinite(scores).all() or not torch.isfinite(attention).all():
            raise ValueError("Nonfinite native multichannel outputs")
        seconds = time.perf_counter() - start
    delta = (first_fusion.detach() - before).abs().max().item()
    if delta == 0:
        raise ValueError("Failed to update spatial attention")
    report = dict(
        scope="original multichannel training path, two training-only diagnostic steps, no evaluation score",
        training_session=rec["session"],
        array=array["recording"],
        source_sha256=[digest(x) for x in paths],
        source_commit=actual,
        initializer_sha256=INIT,
        recipe_sha256=digest(recipe / "conf/channel_att_hidden_256_ft_base_8sec.toml"),
        state_entries_exactly_initialized=len(restored),
        absent_in_mono_initializer=missing,
        unused_source_entries=unexpected,
        losses=losses,
        training_windows=training_windows,
        seconds=seconds,
        device=str(accel.device),
        final_weights_available=False,
        local_batch_size=1,
        physical_channels=7,
        training_tensor_channels=8,
        attention_shape=list(attention.shape),
        powerset_scores_shape=list(scores.shape),
        maximum_fusion_parameter_change=delta,
    )
    with a.output.open("x") as f:
        json.dump(report, f, indent=2)


if __name__ == "__main__":
    main()
