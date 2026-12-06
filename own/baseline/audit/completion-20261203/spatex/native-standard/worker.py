"""Use the native matched evaluation path on the standard training endpoint."""
import importlib.util
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
COR = HERE.parents[2] / "spatex-full-pair-training/direction/corrected"
sys.path.insert(0, str(COR))
from local import CFG, ORIG, dump, get_pt, modules, dataset, read, record, render
from outcome import score


def main():
    import torch
    import overlay
    job, stage = sys.argv[1:]
    assert stage == "eval-standard-heldout" and torch.cuda.device_count() == 1
    spec = importlib.util.spec_from_file_location("native_paired_worker", ORIG.parent/"worker.py")
    impl = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(impl)
    impl.leases()
    torch.cuda.set_per_process_memory_fraction(float(os.environ["PAIR_MEMORY_FRACTION"]), 0)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.manual_seed(230)
    ds, net = modules()
    overlay.apply_block_checkpointing()
    standard = read(ORIG/"train-standard/done.json")
    paired = read(ORIG/"train-paired/done.json")
    assert standard["initial"] == paired["initial"]
    assert len(standard["updates"]) == len(paired["updates"]) == 12
    assert standard["skipped"] == paired["skipped"] == 0
    group = read(COR/"preflight.json")["groups"]["heldout"]
    sampler = dataset(ds, "heldout")
    scenes = []
    for row in group["rows"]:
        scene = render(sampler, row["i"])
        assert dict(i=row["i"], **record(scene)) == row
        scenes.append(scene)
    model = net.Net(**read(CFG)["model_params"]).cuda()
    digest = standard["weights_sha256"]
    model.load_state_dict(get_pt(ORIG/"train-standard/endpoint.pt",digest)["model_state_dict"])
    rows = impl.evaluate(model, scenes, group["offset"], group)
    for row, item in zip(rows, group["rows"], strict=True):
        row["dataset_index"] = item["i"]
    native = COR / read(COR/"status.json")["attempt"]
    other = read(native/"comparison.json")["endpoints"]
    all_scores = {"standard": score(rows,group["rows"])}
    for name in ("release85","paired","corrected"):
        key = f"eval-{name}-heldout"
        arm = read(native/key/"done.json")
        assert [r["mix"] for r in rows] == [r["mix"] for r in arm["rows"]]
        all_scores[name] = score(arm["rows"],group["rows"])
        assert all_scores[name] == other[key]
    dump(HERE/job/stage/"done.json",dict(stage=stage,weights_sha256=digest,rows=rows,
         endpoints=all_scores,peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved()))


if __name__ == "__main__":
    main()
