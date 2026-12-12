"""Measure field information at the frozen encoder and the resumed T1 projector on unseen speakers."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

here = Path(__file__).resolve().parent
root = here.parents[1]
sys.path.insert(0, str(root / "recipes/phasecoder_llm_20261202"))
import pllm_common as C

data = C.OUT / "data"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def gather(split, projector):
    index = json.loads((data / f"index-{split}.json").read_bytes())
    specs = data / f"specs-{split}.jsonl"
    scenes = [json.loads(line) for line in specs.read_text().splitlines()]
    # Select training scenes by ID only. Score every available development scene.
    if split == "train":
        scenes = sorted(scenes, key=lambda sc: hashlib.sha256(sc["id"].encode()).digest())[:384]
    table = data / f"emb-{split}.npy"
    frozen = np.load(table, mmap_mode="r")
    heads = np.load(data / f"enc-{split}.npy", mmap_mode="r")
    source, pre, post = [], [], []
    empty = 0
    with torch.inference_mode(), torch.autocast("cpu", dtype=torch.bfloat16):
        for sc in scenes:
            entry = index[sc["id"]]
            starts = np.arange(entry["K"]) * C.HOP
            for i, s in enumerate(sc["sources"]):
                if s["dropped"]:
                    continue
                valid = (starts >= s["start"]) & (starts + C.WIN <= s["start"] + s["n"])
                for j, other in enumerate(sc["sources"]):
                    if j != i and not other["dropped"]:
                        valid &= (starts + C.WIN <= other["start"]) | (starts >= other["start"] + other["n"])
                cursor = entry["offset"] + np.flatnonzero(valid)
                if not len(cursor):
                    empty += 1
                    continue
                tokens = torch.from_numpy(frozen[cursor].astype("f4"))
                pre.append(tokens.mean(0).numpy())
                post.append(projector(tokens).float().mean(0).numpy())
                source.append(dict(id=sc["id"], speaker=s["spk"], index=i, frames=len(cursor),
                    physical=[s["az"], s["polar"], s["dist"]],
                    head_histograms=[np.bincount(heads[cursor, k], minlength=n).tolist()
                                     for k,n in enumerate([38,13,18])]))
    return np.stack(pre), np.stack(post), source, dict(scenes=len(scenes), sources=len(source),
        without_whole_window=empty, specs=sha(specs), index=sha(data / f"index-{split}.json"),
        embeddings=sha(table), heads=sha(data / f"enc-{split}.npy"))


def ridge(train, dev, y):
    # Same dual ridge penalty as the existing fixed-question azimuth readout.
    train = train.astype("f8")
    center = train.mean(0)
    train -= center
    gram = train @ train.T
    reg = .01 * np.trace(gram) / len(gram)
    coef = np.linalg.solve(gram + reg * np.eye(len(gram)), y - y.mean(0))
    return (dev - center) @ train.T @ coef + y.mean(0)


def metrics(pred, gold):
    error = np.abs(pred - gold)
    error[:, 0] = np.abs((pred[:, 0] - gold[:, 0] + 180) % 360 - 180)
    def grid(row):
        return C.snap_az(row[0]), C.snap_el(row[1]), int(C.snap_dist_dm(row[2]))
    correct = np.asarray([grid(p) for p in pred]) == np.asarray([grid(p) for p in gold])
    return dict(mean_absolute_error_deg_deg_m=error.mean(0).tolist(), exact_source_fields=correct.sum(0).tolist(),
                all_three_exact=int(correct.all(1).sum()))


def main():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    ck = here.parent / "final-20261206/gemma/resume.pt"
    identity = sha(ck)
    state = torch.load(ck, mmap=True, map_location="cpu", weights_only=False)
    assert sha(ck) == identity
    step = state["global_step"]
    with torch.device("meta"):
        proj = torch.nn.Sequential(torch.nn.Linear(256,2048), torch.nn.GELU(), torch.nn.Linear(2048,2048))
    proj.load_state_dict({k.removeprefix("net."):v for k,v in state["proj"].items()}, assign=True)
    proj.eval()
    del state
    train, dev = [gather(split,proj) for split in ("train","val")]
    fields = lambda row: np.array([item["physical"] for item in row])
    assert not {s["speaker"] for s in train[2]} & {s["speaker"] for s in dev[2]}
    gold, actual = fields(dev[2]), fields(train[2])
    az = np.deg2rad(actual[:,0])
    y = np.column_stack((np.cos(az), np.sin(az), actual[:,1:]))
    scores = {}
    for name, values in (("train_mean",np.tile(y.mean(0),(len(gold),1))),
                         ("encoder",ridge(train[0],dev[0],y)), ("projector",ridge(train[1],dev[1],y))):
        pred = np.column_stack((np.rad2deg(np.arctan2(values[:,1],values[:,0])) % 360, values[:,2:]))
        scores[name] = metrics(pred,gold)
        for row, prediction in zip(dev[2], pred, strict=True):
            row[name] = prediction.tolist()
    result = dict(checkpoint_sha256=identity, step=step, projector_dtype="cpu autocast bf16",
        input="mean over complete speaker-isolated 250 ms windows at 160 ms hop (oracle spans)",
        units=["azimuth in degrees","polar angle in degrees","distance in metres"], train=train[3],
        development=dev[3], scores=scores, dev_sources=dev[2])
    print(json.dumps(result,indent=1))


if __name__ == "__main__":
    main()
