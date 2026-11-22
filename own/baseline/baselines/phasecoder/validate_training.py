"""Exercise the real encoder update, resume and stage transition on disposable contract fixtures."""
import json
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
from baselines.phasecoder import train


def main():
    rng = np.random.default_rng(2026)
    with tempfile.TemporaryDirectory(dir='/dev/shm') as work:
        root = Path(work)
        runs = {}
        for stage in train.STAGES:
            manifest = {"stage":stage, "label_provenance":"Artificial head indices for software validation"}
            for split in ("train", "dev"):
                path = root / f"{stage}-{split}.npz"
                noise = dict(distractor_wave=rng.normal(0,.1,(1,4000,3)).astype("float32"),
                             no_source_labels=np.array([37,17,12])) if stage=="distractors" else {}
                np.savez(path, **noise, wave=rng.normal(0,0.1,(1,4000,3)).astype("float32"), sample_rate=16000,
                         positions_m=rng.normal(0,.02,(1,3,3)), labels=np.array([[1,2,3]]))
                manifest[split] = [dict(file=path.name, sha256=train.checksum(path), leakage_groups=[split])]
            meta = root/(stage+".json")
            meta.write_text(json.dumps(manifest))
            dest = root/(stage+".npz")
            args = ["train","--manifest",str(meta),"--stage",stage,"--output",str(dest),
                    "--weight-decay","0.01","--batch-size","1"]
            if stage=="distractors":
                args += ["--parent",str(root/'clean.npz')]
            for limit in ([1,2] if stage=="clean" else [1]):
                with patch.object(sys, "argv", args+["--max-steps",str(limit)]):
                    train.main()
                with np.load(dest) as state:
                    receipt = json.loads(str(state["metadata"]))
                    weights = state["net/dense_azimuth/kernel"].copy()
                assert receipt["step"] == limit and np.isfinite(receipt["dev_loss"])
                if stage=="clean" and limit==1:
                    initial = weights
                if stage=="clean" and limit==2:
                    assert not np.array_equal(initial,weights), "No head parameter update"
                if stage=="distractors":
                    assert receipt["protocol"]["parent_sha256"] == train.checksum(root/"clean.npz")
                runs[f"{stage}_{limit}"] = {k: receipt[k] for k in ("step","train_loss","dev_loss")}
        print(json.dumps(dict(scope="Software fixture; three microphones, B=1. No baseline performance.",
                              jax=train.jax.__version__, runs=runs),indent=2))


if __name__=="__main__":
    main()
