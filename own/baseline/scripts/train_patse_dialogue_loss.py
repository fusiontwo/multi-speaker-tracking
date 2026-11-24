"""Train PATSE on complete target dialogues with the same seam schedule as local inference."""
import argparse
import fcntl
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
from baselines.patse.training import atomic_save, configure, restore_rng, rng_state, source_hashes, upstream_disconnected_parameters
from common.file_hash import sha256_file
from scripts.serial_experiments import save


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


def publish_block(folder, state, digest):
    result = dict(**state["block"], checkpoint_sha256=digest)
    target = folder / f'rooms_{result["end"]:04d}.json'
    if target.exists() and json.loads(target.read_text()) != result:
        raise ValueError(f"Saved evidence differs from durable checkpoint: {target}")
    save(target, result)
    if result["end"] == result["total"]:
        save(folder / "completion.json", result)


def main():
    from experiments.patse_recovered_training import SceneAudio

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights_dir", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("--train-rooms", type=int, default=1)
    parser.add_argument("--strict-determinism", action="store_true")
    parser.add_argument("--resumable-pass", action="store_true",
                        help="Use receipt as an evidence directory and train all registered training rooms in blocks")
    args = parser.parse_args()
    if args.resumable_pass:
        if not args.strict_determinism or args.train_rooms < 1:
            parser.error("A resumable pass requires strict determinism and a positive room block size")
        args.receipt.mkdir(exist_ok=True, parents=True)
        args.checkpoint.parent.mkdir(exist_ok=True, parents=True)
        # Keep the handle open until the training process exits.
        lock = args.checkpoint.with_suffix(".lock").open("a")
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    elif args.checkpoint.exists() or args.receipt.exists():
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
    offset = 0
    prior_hash = proof["checkpoint_sha256"]
    if args.resumable_pass:
        # Historical optimization used cropped targets. Every training dialogue
        # must be seen once by the full-dialogue objective, including those rooms.
        available = [r for r in scenes if r["split"] == "train"]
        sources = {**source_hashes(), **{str(f): sha256_file(f) for f in
                   (Path(__file__), Path("experiments/patse_recovered_training.py"),
                    Path("baselines/spatialnet/verified_source.py"))}}
        contract = dict(plan=sha256_file(plan), config=sha256_file(CONFIG), parent=prior_hash,
                        sources=sources, seed=2026, strict=True, torch=str(torch.__version__), cuda=torch.version.cuda)
        if args.checkpoint.exists():
            prior_hash = sha256_file(args.checkpoint)
            prior = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
            if prior.get("contract") != contract or prior["kind"] != "patse_dialogue_pass":
                raise ValueError("Resumed optimizer, sources, or training inputs differ")
            offset = prior["block"]["end"]
            if not 0 < offset <= len(available) or prior["train_rooms"] != [r["session"] for r in available[:offset]]:
                raise ValueError("The saved room sequence differs from the frozen training manifest")
            publish_block(args.receipt, prior, prior_hash)
            if offset == len(available):
                return
            model.load_state_dict(prior["state_dict"], strict=True)
            opt.load_state_dict(prior["optimizer"])
            restore_rng(prior["rng"])
            del prior
        elif any(args.receipt.glob("rooms_*.json")):
            raise ValueError("Saved receipts require their matching optimizer checkpoint")
    elif not 1 <= args.train_rooms <= len(available):
        raise ValueError("Requested training rooms outside available training split")
    renderer = SceneAudio()
    commit = json.loads(CONFIG.read_text())["dns_commit"]
    def render(scene):
        with tempfile.TemporaryDirectory() as cache:
            return tensors(scene, renderer.render(scene, commit, cache), model, "cuda")
    dev = next(r for r in scenes if r["split"] == "dev")
    before_validation = rng_state() if args.resumable_pass else None
    dev_room = render(dev)
    before = validate(model, dev_room)
    if args.resumable_pass:
        restore_rng(before_validation)
    rows = []
    model.train()
    disconnected = upstream_disconnected_parameters(model)
    for scene in available[offset:offset + args.train_rooms]:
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
    training_rng = rng_state() if args.resumable_pass else None
    after = validate(model, dev_room)
    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    if args.resumable_pass:
        end = offset + len(rows)
        block = dict(start=offset, end=end, total=len(available), prior_sha256=prior_hash,
                     training=rows, dev=dict(session=dev["session"], render=dev_room[-1], before=before, after=after))
        state = dict(kind="patse_dialogue_pass", contract=contract, state_dict=model.state_dict(),
                     optimizer=opt.state_dict(), rng=training_rng, train_rooms=[r["session"] for r in available[:end]], block=block)
        atomic_save(state, args.checkpoint)
        publish_block(args.receipt, state, sha256_file(args.checkpoint))
        print(f"Completed {end}/{len(available)} full training dialogues", flush=True)
        return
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
