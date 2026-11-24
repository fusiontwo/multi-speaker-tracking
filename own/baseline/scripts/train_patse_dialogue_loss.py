"""Train PATSE on complete target dialogues with the same seam schedule as local inference."""
import argparse
import json
from pathlib import Path
import tempfile

import numpy as np
import torch
from torch.utils.checkpoint import checkpoint

from baselines.patse.components import activity_aware_loss
from baselines.patse.model import phases_from_geometry, pretrained_backbone_model
from baselines.patse.session_inference import chunk_plan, extract_session
from baselines.patse.simulated_dialogues import CONFIG, ROOT
from baselines.patse.training import atomic_save, configure, upstream_disconnected_parameters
from common.file_hash import sha256_file


def estimate_dialogue(model, waveform, phase):
    """Keep every real sample once and recompute activations of one 4 s chunk at a time."""
    chunk = 4 * model.sample_rate
    predictions = []
    for region in chunk_plan(waveform.shape[-1], chunk, chunk // 2):
        start = region["start"]
        segment = waveform[None, :, start:region["real_end"]]
        segment = torch.nn.functional.pad(segment, (0, region["right_padding"]))
        prediction = checkpoint(model, segment, phase[None], use_reentrant=False, preserve_rng_state=True)
        left, right = region["keep_start"] - start, region["keep_end"] - start
        predictions.append(prediction[0, left:right])
    return torch.cat(predictions)


def tensors(scene, raw, model, device):
    audio, references, masks, evidence = raw
    microphones = torch.tensor(scene["microphones"], dtype=torch.float32, device=device)[None]
    frequencies = torch.arange(model.win // 2 + 1, device=device) * model.sample_rate / model.win
    phases = []
    for speaker in scene["speakers"]:
        unit = np.asarray(speaker["xyz"]) - scene["center"]
        direction = torch.tensor(unit / np.linalg.norm(unit), dtype=torch.float32, device=device)[None]
        phases.append(phases_from_geometry(microphones, direction, frequencies, 343.))
    return (torch.as_tensor(audio, device=device), torch.as_tensor(references, device=device),
            torch.as_tensor(np.stack(masks), device=device), torch.cat(phases), evidence)


@torch.inference_mode()
def validate(model, room):
    audio, refs, masks, phases, _ = room
    model.eval()
    waves, _ = extract_session(model, audio, phases, seam_policy="midpoint_cut_with_zero_tail_padding")
    return [float(activity_aware_loss(w, r, m, 1e-8)) for w, r, m in zip(waves, refs, masks)]


def main():
    from experiments.patse_recovered_training import SceneAudio

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights_dir", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("--train-rooms", type=int, default=1)
    parser.add_argument("--strict-determinism", action="store_true")
    args = parser.parse_args()
    if args.checkpoint.exists() or args.receipt.exists():
        raise FileExistsError("Specify new checkpoint and receipt paths")
    configure(2026)
    proof = json.loads((args.weights_dir / "milestone_71.json").read_text())
    parent = args.weights_dir / "milestone_71.pt"
    plan = ROOT / "scenes.jsonl"
    if sha256_file(parent) != proof["checkpoint_sha256"] or sha256_file(plan) != json.loads((ROOT/"plan.json").read_text())["plan_sha256"]:
        raise ValueError("Changed initial checkpoint or scene plan")
    model, _ = pretrained_backbone_model(device="cuda")
    if args.strict_determinism:
        from baselines.patse.deterministic_pool import install
        install()
    # Outer activation recomputation must not advance running statistics twice.
    if any(getattr(m, "track_running_stats", False) for m in model.modules()):
        raise ValueError("Unaccounted state in the model's checkpointed forward")
    state = torch.load(parent, map_location="cpu", weights_only=True)
    model.load_state_dict(state["state_dict"], strict=True)
    opt = torch.optim.Adam(model.parameters(), lr=5e-4)
    opt.load_state_dict(state["optimizer"])
    used = {r["session"] for r in state["rooms"]}
    del state
    scenes = [json.loads(line) for line in plan.read_text().splitlines()]
    available = [r for r in scenes if r["split"] == "train" and r["session"] not in used]
    if not 1 <= args.train_rooms <= len(available):
        raise ValueError("Requested training rooms outside available training split")
    renderer = SceneAudio()
    commit = json.loads(CONFIG.read_text())["dns_commit"]
    def render(scene):
        with tempfile.TemporaryDirectory() as cache:
            return tensors(scene, renderer.render(scene, commit, cache), model, "cuda")
    dev = next(r for r in scenes if r["split"] == "dev")
    dev_room = render(dev)
    before = validate(model, dev_room)
    rows = []
    model.train()
    disconnected = upstream_disconnected_parameters(model)
    for scene in available[:args.train_rooms]:
        audio, refs, masks, phases, material = render(scene)
        losses = []
        for ref, mask, phase in zip(refs, masks, phases):
            opt.zero_grad(set_to_none=True)
            wave = estimate_dialogue(model, audio, phase)
            if wave.shape != ref.shape or not torch.isfinite(wave).all():
                raise ValueError("Incomplete target dialogue or nonfinite output")
            loss = activity_aware_loss(wave, ref, mask, 1e-8)
            loss.backward()
            if {n for n,p in model.named_parameters() if p.grad is None} != disconnected:
                raise ValueError("Unexpected disconnected parameters")
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
            opt.step()
            losses.append(dict(loss=loss.item(), gradient_norm=norm.item(), samples=ref.numel(), silent_samples=int(mask.sum())))
        rows.append(dict(session=scene["session"], targets=losses, render=material))
        print(scene["session"], losses, flush=True)
    after = validate(model, dev_room)
    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    atomic_save(dict(kind="patse_dialogue_loss", config=model.configuration(), state_dict=model.state_dict(),
                     optimizer=opt.state_dict(), parent_sha256=proof["checkpoint_sha256"], train_rooms=[r["session"] for r in rows]),
                args.checkpoint)
    result = dict(seed=2026, strict_determinism=args.strict_determinism, plan_sha256=sha256_file(plan), parent_sha256=proof["checkpoint_sha256"],
                  checkpoint_sha256=sha256_file(args.checkpoint), training=rows,
                  dev=dict(session=dev["session"], render=dev_room[-1], before=before, after=after),
                  conditioning="Same native 4 s / 2 s network and midpoint seams. Apply original Eq.12-14 to each "
                               "60 s target dialogue including all silent and active samples. Local choice of loss context. "
                               "First unused training rooms in manifest order, first development room fixed before fitting. "
                               "No test waveforms, no validation-based selection.")
    with args.receipt.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(args.receipt, flush=True)


if __name__ == "__main__":
    main()
