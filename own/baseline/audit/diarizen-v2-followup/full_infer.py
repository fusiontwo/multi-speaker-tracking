"""Observe the native whole-record pipeline in one registered environment."""
import datetime
import hashlib
import inspect
import json
import os
from pathlib import Path
import resource
import sys
import time

import numpy as np


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def save(path, value):
    tmp = path.with_suffix(path.suffix + ".pending")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def infer(regfile, uid, side, out):
    import random
    import platform
    import importlib.metadata
    from contextlib import nullcontext
    import torch
    from diarizen.pipelines.inference import DiariZenPipeline

    reg = json.loads(regfile.read_bytes())
    row, = [r for r in reg["rows"] if r["uri"] == uid]
    art = (Path(__file__).resolve().parents[2] / ".artifacts").resolve()
    assert sys.prefix == str(art / "env" / reg["environments"][side])
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "" and not torch.cuda.is_available()
    assert str(torch.__version__) == reg["torch"][side] and sha(row["path"]) == row["flac_sha256"]
    torch.set_num_threads(reg["threads"])
    torch.set_num_interop_threads(reg["interop"])
    random.seed(reg["seed"])
    np.random.seed(reg["seed"])
    torch.manual_seed(reg["seed"])
    safe = nullcontext()
    if hasattr(torch.serialization, "safe_globals"):
        from pyannote.audio.core.task import Problem, Resolution, Specifications
        safe = torch.serialization.safe_globals([Problem, Resolution, Specifications, torch.torch_version.TorchVersion])
    with safe:
        p = DiariZenPipeline(art / "models/diarizen-v2", str(art/"models/embedding/pytorch_model.bin"))
    assert p._segmentation.batch_size == p.embedding_batch_size == reg["batch_size"]
    assert str(p._segmentation.device) == "cpu"
    sources = {}
    for obj, relative in [(type(p), "diarizen/pipelines/inference.py"),
                          (type(p._segmentation.model), "diarizen/models/eend/model_wavlm_conformer.py"),
                          (type(p._segmentation), "pyannote-audio/pyannote/audio/core/inference.py"),
                          (p.get_embeddings, "pyannote-audio/pyannote/audio/pipelines/speaker_diarization.py"),
                          (type(p.clustering), "pyannote-audio/pyannote/audio/pipelines/clustering.py")]:
        path = Path(inspect.getfile(obj)).resolve()
        sources[relative] = dict(path=str(path), sha256=sha(path))
        assert sources[relative]["sha256"] == reg["canonical_source_sha256"][relative], relative
    meta = dict(uri=uid, side=side, reg_sha256=sha(regfile), python=sys.executable, python_version=platform.python_version(),
                versions={k:importlib.metadata.version(k) for k in ("torch","torchaudio","numpy","scipy","scikit-learn","pyannote.audio")},
                torch_runtime=str(torch.__version__), source=sources, config=p.PIPELINE_PARAMS, device="cpu", batch=32,
                frames=row["frames"], flac_sha256=row["flac_sha256"], cpu_affinity=sorted(os.sched_getaffinity(0)),
                intra=torch.get_num_threads(), inter=torch.get_num_interop_threads(), seed=reg["seed"],
                started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
    save(out/"runtime.json", meta)
    start = time.monotonic()
    arrays = {}
    chunks = 0
    batches = 0
    total = 1 + (max(0,row["frames"]-256000)+25599)//25600

    def progress(stage, **counts):
        save(out/"progress.json", dict(uri=uid, side=side, stage=stage, elapsed_s=time.monotonic()-start,
             updated_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(), **counts))

    def capture(name, array):
        if array is None:
            arrays[name] = None
            return
        array = np.asarray(array)
        path = out / (name+".npy")
        np.save(path, array, allow_pickle=False)
        arrays[name] = dict(shape=list(array.shape), dtype=str(array.dtype), sha256=sha(path))

    def raw_scores(module, inputs, result):
        nonlocal chunks, batches
        raw = result.detach().cpu().numpy()
        capture(f"powerset-{batches:04}", raw)
        batches += 1
        chunks += raw.shape[0]
        progress("segmentation", completed_chunks=chunks, total_chunks=total, batches=batches)

    p._segmentation.model.register_forward_hook(raw_scores)
    get_seg = p.get_segmentations
    get_emb = p.get_embeddings
    reconstruct = p.reconstruct
    cluster_type = type(p.clustering)
    native_cluster = cluster_type.__call__

    def segmentation(file, **kwargs):
        wave = file["waveform"].numpy()
        assert file["sample_rate"] == 16000 and wave.shape == (1, row["frames"]) and wave.dtype == np.float32
        meta["decoded_float32_sha256"] = hashlib.sha256(memoryview(wave).cast("B")).hexdigest()
        assert meta["decoded_float32_sha256"] == row["pcm_float32_sha256"], "decoded PCM changed"
        save(out/"runtime.json", meta)
        progress("segmentation", completed_chunks=0, total_chunks=total)
        x = get_seg(file, **kwargs)
        assert chunks == total == x.data.shape[0]
        capture("hard_activity", x.data)
        return x

    def embeddings(file, seg, **kwargs):
        capture("filtered_activity", seg.data)
        def hook(name, artifact, total, completed):
            progress("embeddings", completed_batches=completed, total_batches=total)
        x = get_emb(file, seg, hook=hook, **kwargs)
        capture("embeddings", x)
        return x

    def clustering(instance, *args, **kwargs):
        progress("clustering")
        x = native_cluster(instance, *args, **kwargs)
        for name, a in zip(("raw_assignments","cluster_scores","centroids"), x):
            capture(name, a)
        return x

    def reconstruction(seg, assignments, count):
        capture("active_assignments", assignments)
        capture("speaker_count", count.data)
        x = reconstruct(seg, assignments, count)
        capture("diarization", x[0].data)
        return x

    object.__setattr__(p,"get_segmentations",segmentation)
    object.__setattr__(p,"get_embeddings",embeddings)
    object.__setattr__(p,"reconstruct",reconstruction)
    cluster_type.__call__ = clustering
    hyp = p(row["path"], sess_name=uid)
    rttm = out/"hyp.rttm"
    rttm.write_text(hyp.to_rttm())
    assert len(rttm.read_bytes()) > 0
    save(out/"receipt.json", dict(**meta, arrays=arrays, rttm_sha256=sha(rttm), turns=len(rttm.read_text().splitlines()),
                                 speakers=len(hyp.labels()), inference_seconds=time.monotonic()-start,
                                 max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    progress("inference complete", completed_chunks=chunks, total_chunks=total)


def compare(folder):
    dirs = [folder/side/json.loads((folder/side/"inference.json").read_bytes())["attempt"]
            for side in ("release","comparison")]
    a, b = [json.loads((d/"receipt.json").read_bytes()) for d in dirs]
    assert a["decoded_float32_sha256"] == b["decoded_float32_sha256"] and a["arrays"].keys() == b["arrays"].keys()
    stages = {}
    for name, left in a["arrays"].items():
        right = b["arrays"][name]
        if left is None or right is None:
            stages[name] = dict(absent=[left is None, right is None])
            continue
        paths = [d/(name+".npy") for d in dirs]
        assert all(sha(p)==rec["sha256"] for p,rec in zip(paths,(left,right)))
        x,y = (np.load(p, mmap_mode="r") for p in paths)
        stat = dict(shape=[list(x.shape),list(y.shape)], byte_equal=left["sha256"] == right["sha256"])
        if x.shape == y.shape:
            valid = np.isfinite(x) & np.isfinite(y)
            stat.update(changed=int(np.count_nonzero((x!=y) & ~(np.isnan(x)&np.isnan(y)))),
                        finite_mask_changes=int(np.count_nonzero(np.isfinite(x)!=np.isfinite(y))),
                        max_finite_abs_delta=float(np.max(np.abs(x[valid].astype(float)-y[valid]))) if valid.any() else None)
            if name.startswith("powerset-"):
                stat["argmax_mismatches"] = int(np.count_nonzero(x.argmax(axis=-1)!=y.argmax(axis=-1)))
            if name=="active_assignments":
                active=x>=0
                stat["same_active_slots"] = np.array_equal(active,y>=0)
                pairs=np.unique(np.stack([x[active],y[active]],axis=-1),axis=0)
                stat["same_partition"] = bool(stat["same_active_slots"] and
                    len(np.unique(pairs[:,0]))==len(pairs)==len(np.unique(pairs[:,1])))
        stages[name] = stat
    save(folder/"stages.json", dict(shared_float32_sha256=a["decoded_float32_sha256"], stages=stages,
                                   rttm_byte_equal=a["rttm_sha256"]==b["rttm_sha256"]))


if __name__ == "__main__":
    if sys.argv[1]=="compare":
        compare(Path(sys.argv[2]))
    else:
        infer(Path(sys.argv[1]),sys.argv[2],sys.argv[3],Path(sys.argv[4]))
