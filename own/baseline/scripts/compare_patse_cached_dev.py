"""Run both frozen separators on every registered cached window of development room 0."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from baselines.patse.supervised_inference import load_supervised
from baselines.patse.training import configure, objective
from baselines.patse.training_data import SupervisedDataset
from common.file_hash import sha256_file
from evaluation.metrics import si_sdr


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--reverse", action="store_true")
    args = parser.parse_args()
    manifest = Path("data_external/patse_simulation/first_1_each_split/manifest.json")
    audit = Path("results/audit_16/confirm_20261125/patse_95_optimizer_audit.json")
    proof = json.loads(audit.read_text())
    checkpoints = [Path("results/metrics/four_model_validation/patse/rooms_77.pt"),
                   Path(".runtime/audit16_patse_room_pass/rooms_0095.pt")]
    hashes = list(map(sha256_file, checkpoints))
    if hashes != [proof["baseline_sha256"], proof["checkpoint_sha256"]]:
        raise ValueError("Checkpoint identity mismatch")
    ds = SupervisedDataset(manifest, "dev", sample_rate=16000, samples=64000)
    state = torch.load(checkpoints[1], weights_only=True, mmap=True, map_location="cpu")
    if len(ds) != 22 or {r["room_id"] for r in ds.rows} != {"dev_0000"} or any(
            r["session"] == "dev_0000" for r in state["rooms"]):
        raise ValueError("Development coverage or split changed")
    configure(2026)
    torch.set_num_threads(2)
    model, _ = load_supervised(checkpoints[0], "cpu")
    rows = {}
    means = {}
    with torch.inference_mode():
        for idx, label in enumerate(("77", "95")):
            if idx:
                model.load_state_dict(state["state_dict"], strict=True)
            for i in (reversed(range(len(ds))) if args.reverse else range(len(ds))):
                item = {k:v[None] for k,v in ds[i].items()}
                loss, estimate = objective(model, item, 1e-8, "cpu")
                ref, mix, out = item["reference"][0].numpy(), item["mixture"][0,0].numpy(), estimate.flatten().numpy()
                rec = rows.setdefault(ds.rows[i]["id"], {"input_sha256": ds.rows[i]["sha256"]})
                rec[label] = dict(loss=float(loss), SI_SDRi_dB=float(si_sdr(ref,out)-si_sdr(ref,mix)),
                                  estimate_sha256=hashlib.sha256(out.astype("<f4").tobytes()).hexdigest())
            means[label] = {k:np.mean([r[label][k] for r in rows.values()]) for k in ("loss","SI_SDRi_dB")}
    result = dict(manifest_sha256=sha256_file(manifest), weights=hashes, torch=torch.__version__,
                  scope="dev_0000, two known target directions, 22 overlapping four-second mixed-activity windows",
                  reverse=args.reverse, means=means, examples=rows)
    with args.output.open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)
    print(means,flush=True)


if __name__ == "__main__":
    main()
