"""Compare a signed PATSE room-training continuation to the frozen baseline on the original six development rooms."""
import argparse
import json
from pathlib import Path
import tempfile
from unittest.mock import patch

import numpy as np
import torch

from baselines.patse.supervised_inference import load_supervised
from baselines.patse.train_dialogues import windows
from baselines.patse.training import configure, objective
from common.file_hash import sha256_file
from experiments import patse_target_validation as original


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "receipt", "protocol", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--inspect", action="store_true", help="Verify training tensors, optimizer and split before GPU evaluation")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    selected = json.loads((original.OUT/"selected.json").read_text())
    plan = json.loads(original.PLAN.read_text())
    earlier = Path(selected["weight"])
    proof = json.loads(args.receipt.read_text())
    if (sha256_file(args.protocol) != proof["protocol_sha256"] or sha256_file(args.checkpoint) != proof["state_sha256"]
            or sha256_file(earlier) != selected["sha256"] or sha256_file(original.PLAN) != selected["plan"]):
        raise ValueError("Changed training checkpoint, starting model or validation protocol")
    state = torch.load(args.checkpoint, weights_only=True, mmap=True, map_location="cpu")
    history = state["rooms"]
    dev = plan["rooms"]["dev"]
    parent_history = json.loads((original.OLD/"room_history.json").read_text())
    if (not parent_history or history[:len(parent_history)] != parent_history
            or sha256_file(original.OLD/"milestone_71.pt") != plan["optimizer"]):
        raise ValueError("Continuation and dev-selected model do not share the verified parent")
    earlier_count = next(r["rooms"] for r in selected["history"] if r["weight"] == selected["weight"])
    earlier_training = plan["rooms"]["train"][:earlier_count]
    later_training = [r["session"] for r in history[len(parent_history):] if r["split"]=="train"]
    training_rosters = dict(parent_sha256=plan["optimizer"], common_parent_rooms=len(parent_history),
                            baseline_additional_training_rooms=earlier_training,
                            continuation_additional_training_rooms=later_training,
                            shared_additional_rooms=sorted(set(earlier_training) & set(later_training)))
    if (len(history) != proof["end_rooms"] or history[proof["start_rooms"]:] != proof["new_rooms"]
            or sum(r["windows"] for r in history if r["split"]=="train") != proof["train_updates"]
            or len(set(dev)) != len(dev) or len(dev) != 6 or set(dev) & {r["session"] for r in history}
            or len({(r["epoch"],r["session"]) for r in history}) != len(history)
            or set(dev) & set(plan["rooms"]["test"])):
        raise ValueError("Development leakage or inconsistent optimizer history")
    if args.inspect:
        model, metadata = load_supervised(earlier, "cpu")
        if metadata["config"] != json.loads(args.protocol.read_text())["model"]:
            raise ValueError("Checkpoint architectures differ")
        parameters = dict(model.named_parameters())
        first = model.state_dict()
        model.load_state_dict(state["state_dict"], strict=True, assign=True)
        changed = [name for name, param in model.named_parameters()
                   if not torch.equal(first[name], param)]
        steps = sorted({int(slot["step"]) for slot in state["optimizer"]["state"].values() if "step" in slot})
        if not changed or not steps or any(not torch.isfinite(p).all() for p in model.parameters()):
            raise ValueError("Invalid learned parameters or missing optimizer state")
        report = dict(rooms=len(history), training_updates=proof["train_updates"], optimizer_step_counts=steps,
                      checkpoint_sha256=proof["state_sha256"], baseline_sha256=selected["sha256"],
                      source_protocol_sha256=proof["protocol_sha256"], plan_sha256=selected["plan"],
                      parameters=len(parameters), changed_parameter_tensors=changed,
                      held_out_development_rooms=dev, training_room_ids=[r["session"] for r in history],
                      training_rosters=training_rosters)
        with args.output.open("x") as stream:
            json.dump(report, stream, indent=2)
            stream.write("\n")
        return
    configure(2026)
    baseline, earlier_weights = load_supervised(earlier, "cuda")
    candidate, _ = load_supervised(earlier, "cuda")
    if earlier_weights["config"] != json.loads(args.protocol.read_text())["model"]:
        raise ValueError("Continuation and development baseline use different model architectures")
    candidate.load_state_dict(state["state_dict"], strict=True)
    del state, earlier_weights
    measured = {}
    with tempfile.TemporaryDirectory(dir=args.checkpoint.parent) as scratch:
        tmp = Path(scratch)
        with patch.object(original,"SCRATCH",tmp), patch.object(original,"OUT",tmp):
            renderer = original.Renderer()
            for sid in dev:
                scene, mixture, refs, masks = renderer.get(sid)
                rendered = tmp/(sid+"_render.json")
                archived = original.PLAN.parent/rendered.name
                if json.loads(rendered.read_text()) != json.loads(archived.read_text()):
                    raise ValueError(f"Rendered input differs from original development registration for {sid}")
                items = list(windows(scene, mixture, refs, masks))
                indices = np.linspace(0,len(items)-1,min(8,len(items)),dtype=int).tolist()
                if not indices:
                    raise ValueError(f"No registered validation windows for {sid}")
                with torch.inference_mode():
                    losses = [[float(objective(model, items[i], 1e-8, "cuda")[0]) for i in indices]
                              for model in (baseline,candidate)]
                if not np.isfinite(losses).all():
                    raise ValueError(f"Non-finite validation loss for {sid}")
                measured[sid] = dict(indices=indices, loss=losses, render_sha256=sha256_file(archived))
                print(sid, len(indices), flush=True)
    averages = [float(np.mean([v for m in measured.values() for v in m["loss"][index]])) for index in range(2)]
    result = dict(scope="Six registered development rooms, fixed geometry and original mixed-activity selector.",
                  device="cuda", torch=torch.__version__, plan_sha256=selected["plan"],
                  checkpoint_paths=[str(earlier),str(args.checkpoint)], weights_sha256=[selected["sha256"],proof["state_sha256"]],
                  current_rooms=len(history), current_updates=proof["train_updates"], training_rosters=training_rosters,
                  loss=averages, meetings=measured)
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
