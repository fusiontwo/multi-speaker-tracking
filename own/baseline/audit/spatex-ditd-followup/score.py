"""Full-scene CPU FP32 inference and independent GCC-PHAT scoring; one resumable JSONL per shard."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
ART = (BASE / ".artifacts").resolve()
TREE = ART / "src/spatex"
DATA = ART / "data/spatex-official-testsets-e644e84"
OLD = ART / "outputs/spatex-official-20261202"
SETS = ("1_4ch_fixed", "9ch_unmatch", "10ch_unmatch")
MICS = dict(zip(SETS, (4, 9, 10)))
CKPT_SHA = "99d873350c1346f6ded2bb1fc45c055381412b8f2d1bf1f2e4f2f7324896d815"
CONFIG = TREE / "configs/spatex_variable.json"
EXTRA = OLD / "independent-cpu/spatex_variable_model_maxmics10.json"
FS = 8000


def digest(value):
    return hashlib.sha256(value).hexdigest()


def file_hash(path):
    return digest(path.read_bytes())


def get_subset_path(subset):
    return DATA / "extracted" / subset / "data/seg_2s" / subset


def independently_score(waves, pair):
    import numpy as np
    # [channels, time]. A positive lag means the first signal is delayed.
    nfft = 1 << (2 * waves.shape[1] - 1).bit_length()
    spectrum = np.fft.rfft(waves.astype(np.float64), n=nfft)
    cross = spectrum[pair[0]] * spectrum[pair[1]].conj()
    corr = np.fft.irfft(cross / (np.abs(cross) + np.finfo(np.float32).eps), n=nfft)
    window = np.concatenate((corr[:, -8:], corr[:, :9]), axis=1)
    peaks = np.sort(window, axis=1)[:, -2:]
    lags = window.argmax(axis=1) - 8
    return lags, peaks[:, 1] == peaks[:, 0], ((peaks[:, 1] - peaks[:, 0]) < 0.01 * np.abs(peaks[:, 1]))


def pair_lags(waves, pair, native, torch):
    import numpy as np
    lags, ties, near = independently_score(waves, pair)
    t = torch.from_numpy(waves)
    tau = native(t[pair[0]], t[pair[1]], FS).detach().cpu().numpy()
    native_lags = np.rint(tau / 125.0).astype(int)
    assert np.max(np.abs(tau - native_lags * 125.0)) < 0.001
    return dict(lag=lags.tolist(), native_lag=native_lags.tolist(),
                ties=int(ties.sum()), near=int(near.sum()))


def signed_control(native, torch):
    import numpy as np
    pair = np.triu_indices(2, 1)
    x = np.zeros((2, 16000), np.float32)
    x[0, 257], x[1, 256] = 1, 1
    for invert, answer in ((False, 1), (True, -3)):
        w = x.copy()
        if invert:
            # Two impulses give a distinct weaker positive peak at lag -3, while
            # the negative zero-lag peak has larger absolute magnitude.
            w.fill(0)
            w[1, 256], w[0, 256], w[0, 253] = 1, -1, 0.4
        q = pair_lags(w, pair, native, torch)
        assert q["lag"] == q["native_lag"] == [answer], q


def run(subset, parity, out):
    import numpy as np
    import soundfile as sf
    import torch
    sys.path.insert(0, str(TREE))
    from pact.inference import load_model, extract
    from src.helpers.utils import compute_itd_gccphat
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "" and torch.__version__ == "2.4.1+cpu"
    assert len(os.sched_getaffinity(0)) <= 2
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    signed_control(compute_itd_gccphat, torch)
    cp = TREE / "checkpoints/spatex_variable.pt"
    assert file_hash(cp) == CKPT_SHA
    cfg = json.loads(CONFIG.read_bytes())
    assert cfg["model_params"]["max_n_mics"] == 8
    cfg["model_params"]["max_n_mics"] = 10
    assert cfg == json.loads(EXTRA.read_bytes())
    model = load_model(str(CONFIG if subset == SETS[0] else EXTRA), str(cp), "cpu")
    assert not model.training
    nmic = MICS[subset]
    pair = np.triu_indices(nmic, 1)
    data = get_subset_path(subset)
    ids = ["%06d" % i for i in range(500)]
    assert all(sorted(p.stem for p in (data/k).glob("*"+ext)) == ids
               for k,ext in (("meta",".json"),("mixture",".wav"),("target",".wav")))
    expected = {}
    for line in (DATA / "files.sha256").read_text().splitlines():
        h,p = line.split(maxsplit=1)
        expected[str(Path(p))] = h
    out.mkdir(exist_ok=True)
    receipt = out / ("%s-%d.jsonl" % (subset, parity))
    run_spec = dict(script=file_hash(Path(__file__)), checkpoint=CKPT_SHA, cfg=file_hash(CONFIG if subset == SETS[0] else EXTRA),
                    torch=str(torch.__version__), threads=torch.get_num_threads(), subset=subset, parity=parity)
    identity = digest(json.dumps(run_spec,sort_keys=True).encode())
    # Commit complete lines only. An interrupted final write is discarded.
    done = {}
    if receipt.exists():
        with receipt.open("rb+") as f:
            while True:
                pos=f.tell();line=f.readline()
                if not line: break
                if not line.endswith(b"\n"):
                    f.truncate(pos);break
                r=json.loads(line)
                assert r["identity"]==identity and r["id"] not in done and r["id"] in ids[parity::2]
                done[r["id"]] = True
    with receipt.open("ab",buffering=0) as f, torch.inference_mode():
        for uid in ids[parity::2]:
            if uid in done: continue
            paths = [data/"mixture"/(uid+".wav"),data/"target"/(uid+".wav"),data/"meta"/(uid+".json")]
            hashes = [file_hash(p) for p in paths]
            assert hashes == [expected[str(p.relative_to(DATA/"extracted"))] for p in paths]
            meta=json.loads(paths[2].read_bytes())
            assert meta["n_valid_mics"]==nmic
            mix,sr=sf.read(str(paths[0]),dtype="float32",always_2d=True)
            assert sr==FS and mix.shape==(16000,nmic)
            xyz=torch.tensor(meta["mic_xyz"],dtype=torch.float32)[None]
            assert xyz.shape==(1,nmic,3)
            started=time.monotonic()
            output=extract(model,torch.from_numpy(mix.T)[None],xyz,meta["azim_deg"])[0].numpy()
            assert output.shape==(nmic,16000) and output.dtype==np.float32 and np.isfinite(output).all()
            target,sr=sf.read(str(paths[1]),dtype="float32",always_2d=True)
            assert sr==FS and target.shape==mix.shape
            pred=pair_lags(output,pair,compute_itd_gccphat,torch)
            ref=pair_lags(target.T,pair,compute_itd_gccphat,torch)
            row=dict(id=uid,identity=identity,subset=subset,mics=nmic,inputs=hashes,
                     output_sha256=digest(output.T.tobytes()),pred=pred,ref=ref,
                     seconds=round(time.monotonic()-started,3))
            f.write((json.dumps(row,separators=(",",":"),allow_nan=False)+"\n").encode())
            done[uid]=True
            if len(done)==1 or len(done)%25==0:print(subset,parity,len(done),"/ 250",flush=True)
    assert not torch.cuda.is_initialized()


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("subset",choices=SETS);p.add_argument("parity",type=int,choices=(0,1))
    p.add_argument("--out",type=Path,default=HERE/"rows")
    args=p.parse_args()
    run(args.subset,args.parity,args.out)
