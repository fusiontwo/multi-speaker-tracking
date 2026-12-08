"""Full-width, CPU-only P15 checkpoint audit. Launch using bash run.sh."""
import hashlib
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import traceback
from types import SimpleNamespace
from unittest.mock import patch

AUDIT = Path(__file__).resolve().parent
BASE = AUDIT.parents[1]
sys.path.insert(0, str(BASE / "tools"))
import test_phasecoder_1p5m_resume as old
import numpy as np

R = old.R
SAMPLES = 8192


def sha(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def write(path, document):
    path.write_text(json.dumps(document, indent=2, allow_nan=False) + "\n")


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def append(path, row):
    with path.open("a") as file:
        file.write(json.dumps(row, allow_nan=False) + "\n")


def fixture(root):
    import soundfile as sf

    old.fixture(root)
    rng = np.random.default_rng(17)
    for path in sorted((root / "speech/train-clean-100").glob("*.flac")):
        sf.write(path, rng.integers(-30000, 30000, SAMPLES, dtype=np.int16), R.FS)
    np.savez(root / "esc.npz", audio=rng.integers(-10000, 10000, 2*SAMPLES, dtype=np.int16),
             off=[0, SAMPLES, 2*SAMPLES], fold=[1, 5])


def input_digest(batch):
    host = {k: np.asarray(v) for k, v in batch.items()}
    return dict(batch=R.params_digest(host),
                samples=[R.params_digest({k: v[i] for k, v in host.items()}) for i in range(len(host["lab"]))])


def validation(fns, esc_val, *, label_empty_context=False, label_rir_support=False):
    win = R.Window()
    win.set([11], wait=False)
    sets = {}
    for name, esc in [("clean", None), ("noisy", esc_val)]:
        batch = R.assemble(np.random.default_rng(25), 4, 4, win, [np.arange(SAMPLES, dtype=np.int16)], esc,
                           label_empty_context=label_empty_context, label_rir_support=label_rir_support)
        sets[name] = {4: dict(wave=fns["wave"](R.to_device(batch)), mpe=batch["mpe"],
                              lab=batch["lab"], truth=batch["truth"])}
    return sets, R.params_digest(sets["clean"][4]["wave"])


def worker(root, run, fault, minutes, cutoff):
    import jax

    assert jax.default_backend() == "cpu" and all(d.platform == "cpu" for d in jax.devices())
    R.OUT, R.TRAIN = root / run, root / run / "train"
    R.RING, R.LIBRI, R.ESC_NPZ = root / "ring", root / "speech", root / "esc.npz"
    R.CFG.update(micro_batch=2, accumulation=2, pool_utterances=2, ring_window=2, val_every=2,
                 warmup=1, stage2_ratio=0.6, peak_lr=0.01, stage2_peak_lr=0.01)
    if not (R.TRAIN / "plan.json").exists():
        sys.argv = ["trainer", "train", "--init", "--stage1-steps", "5", "--steps-per-shard", "2"]
        R.main()
    R.CFG.update(micro_batch=3, accumulation=1)  # Challenge the persisted plan, as in P15.
    state_path = R.TRAIN / "state.json"
    start = old.read(state_path)["data_step"] if state_path.exists() else 0
    jax.config.update("jax_compilation_cache_dir", str(root / "cpu-cache"))
    jax.config.update("jax_persistent_cache_min_compile_time_secs", 0.1)

    def kill(where):
        append(R.OUT / "kills.jsonl", dict(pid=os.getpid(), fault=fault, where=where))
        os.kill(os.getpid(), signal.SIGKILL)

    def model(plan):
        assert (plan["micro_batch"], plan["accumulation"]) == (2, 2)
        hp, graph, params, rest, utils = R.build(R.SMALL, seed=plan["init_seed"])
        _, _, official, _ = R.import_official()
        R.check_mpe(official)
        count = sum(int(np.size(v)) for v in jax.tree_util.tree_leaves(params))
        assert count == 1533253 and (R.FRAME, hp.window_size, hp.hop_size) == (4000, 256, 128)
        assert (hp.transformer_embed_dim, hp.transformer_ff_dim, hp.transformer_num_heads,
                hp.transformer_num_blocks) == (256, 256, 2, 2)
        fns = R.make_fns(graph, rest, hp, utils)
        grad = fns["grad_step"]
        index = 0

        def observed_grad(params, batch):
            nonlocal index
            step, micro = start + index // 2, index % 2
            if (step, micro) == (3, 1) and fault == "micro-3-0":
                kill("entered micro 1 after micro 0 returned to accumulation")
            channels = batch["rir"].shape[1]
            assert batch["mpe"].shape == (2, channels, 256)
            if run == "reference" and micro == 0 and step in (0, 5):
                wave = np.asarray(fns["wave"](batch))
                features = np.asarray(fns["features"](batch))
                assert wave.shape == (2, 4000, channels) and np.isfinite(wave).all() and np.any(wave)
                assert features.shape == (2, 33, 129, 2*channels) and np.isfinite(features).all()
                append(R.OUT / "shapes.jsonl", dict(step=step, noisy="dsp" in batch, params=count,
                       architecture=R.SMALL, stft_window=hp.window_size, stft_hop=hp.hop_size,
                       rir_cap=R.LH, fft_render=R.NFFT, dry_context=R.CTX, layout=R.MIC_LAYOUT,
                       wave=wave.shape, features=features.shape, mpe=batch["mpe"].shape,
                       wave_digest=R.params_digest(wave), features_digest=R.params_digest(features)))
            digests = input_digest(batch)
            loss, grads = jax.block_until_ready(grad(params, batch))
            value = float(loss)
            assert np.isfinite(value)
            append(R.OUT / "trace.jsonl", [step, micro, digests, value])
            index += 1
            return loss, grads

        fns["grad_step"] = observed_grad
        return params, fns

    R.training_model, R.build_val = model, validation
    replace = os.replace
    archive = R.OUT / "saved-opt"
    archive.mkdir(exist_ok=True)

    def observe_replace(src, dst):
        state = old.read(src) if dst == state_path else None
        name = ("complete" if state["complete"] else state["checkpoints"][-1]["tag"]) if state else dst.name
        if fault == "before-" + name:
            kill(f"before replace {dst.name}")
        replace(src, dst)
        if state and run in ("reference", "resume"):
            opt = state["checkpoints"][-1]["opt"]
            if not (archive / opt).exists():
                os.link(R.TRAIN / opt, archive / opt)
        if fault == "after-" + name:
            kill(f"after replace {dst.name}")

    os.replace = observe_replace
    sys.argv = ["trainer", "train", "--minutes", minutes]
    if cutoff:
        sys.argv.extend(["--stage1-cutoff", "2000-01-01T00:00:00+00:00"])
    R.main()


def compare_archive(first, second):
    with np.load(first, allow_pickle=False) as a, np.load(second, allow_pickle=False) as b:
        assert a.files == b.files and np.array_equal(a["__names__"], b["__names__"])
        count, elements = 0, 0
        for key in a.files:
            x, y = a[key], b[key]
            assert (x.dtype, x.shape, x.tobytes()) == (y.dtype, y.shape, y.tobytes()), (first.name, key)
            if key != "__names__":
                count += 1
                elements += x.size
        return dict(leaves=count, elements=elements, npz_sha256=sha(first))


class FullWidth(old.RestartTest):
    def launch(self, run, code, fault="", minutes=55, cutoff=False):
        args = [sys.executable, "-IB", __file__, "worker", self.root, run, fault, str(minutes), str(int(cutoff))]
        began = time.monotonic()
        proc = subprocess.run(args, cwd=self.root, capture_output=True, text=True, timeout=900)
        expected = -signal.SIGKILL if code == 91 else code
        folder = self.root / run / "train"
        state = old.read(folder / "state.json") if (folder / "state.json").is_file() else None
        item = dict(run=run, fault=fault or None, minutes=minutes, cutoff=cutoff, exit_code=proc.returncode,
                    elapsed_s=round(time.monotonic()-began, 3), committed=state["checkpoints"][-1]["tag"] if state else None,
                    data_step=state["data_step"] if state else None)
        self.events.append(item)
        print(json.dumps(item), flush=True)
        self.assertEqual(proc.returncode, expected, (proc.stderr + proc.stdout)[-5000:])
        if fault:
            item["injection"] = rows(folder.parent / "kills.jsonl")[-1]
            self.assertEqual(fault, item["injection"]["fault"])
        return state

    def full_legacy(self):
        state = self.launch("legacy", 0, minutes=0)
        folder = self.root / "legacy/train"
        del state["sampler"]
        for checkpoint in state["checkpoints"]:
            del checkpoint["opt_digest"], checkpoint["recovery_only"]
        R.write_json(folder / "state.json", state)
        opt = folder / state["checkpoints"][-1]["opt"]
        saved = opt.read_bytes()
        opt.unlink()
        with patch.object(R, "TRAIN", folder), self.assertRaisesRegex(FileNotFoundError, "missing committed opt"):
            R.cmd_train(SimpleNamespace(init=False))
        opt.write_bytes(saved)
        resumed = self.launch("legacy", 0, minutes=0)
        self.assertEqual(resumed["sampler"], dict(seed=R.SEED_TRAIN, first_step=1, first_pool=1, steps_per_pool=2))
        with patch.multiple(R, RING=self.root / "ring", LIBRI=self.root / "speech"):
            win = R.Window()
            win.set([0, 1], wait=False)
            pool = R.load_pool(R.train_pool_files(1, 2))
            rng = np.random.default_rng([R.SEED_TRAIN, 1, 1])
            for row in rows(folder.parent / "trace.jsonl")[-2:]:
                batch = R.assemble(rng, int(rng.integers(3, 9)), 2, win, pool)
                self.assertEqual(input_digest({k: v for k, v in batch.items() if k not in ("truth", "mics")}), row[2])


def compare(root):
    ref, replay = root / "reference", root / "resume"
    a, b = (old.read(p / "train/state.json") for p in (ref, replay))
    snapshots = []
    scheduled = {c["tag"]: c for c in b["checkpoints"] if not c["recovery_only"]}
    for c in a["checkpoints"]:
        other = scheduled[c["tag"]]
        for key in ("data_step", "stage", "step_in_stage", "val", "params_digest", "opt_digest"):
            assert c[key] == other[key], (c["tag"], key)
        item = dict(tag=c["tag"], step=c["data_step"], params_digest=c["params_digest"], opt_digest=c["opt_digest"])
        for name, subdir in [("params", "train"), ("opt", "saved-opt")]:
            item[name] = compare_archive(ref / subdir / c[name], replay / subdir / other[name])
        assert item["params"]["elements"] == 1533253
        snapshots.append(item)
    def history(state):
        return { (v["stage"], v["step_in_stage"]): {k:x for k,x in v.items() if k not in ("kst", "seconds")}
                 for v in state["val"] }
    reference_val, resumed_val = history(a), history(b)
    for key, value in reference_val.items():
        assert resumed_val[key] == value, key
    ref_trace, replay_trace = (rows(p / "trace.jsonl") for p in (ref, replay))
    assert len(ref_trace) == 16 and len(replay_trace) == 25
    want = {(s, m): (d, loss) for s, m, d, loss in ref_trace}
    for s, m, d, loss in replay_trace:
        assert (d, loss) == want[s, m] and len(d["samples"]) == 2
    return dict(scheduled=snapshots, scheduled_validation_digest=hashlib.sha256(json.dumps(
                    list(reference_val.values()), sort_keys=True, allow_nan=False).encode()).hexdigest(),
                reference_trace=ref_trace, replay_visits=[[s,m] for s,m,_,_ in replay_trace],
                observed_shapes=rows(ref / "shapes.jsonl"), sampler=b["sampler"], stage1_selected=b["stage1_selected"],
                final=b["final"], data_step=b["data_step"], plan=old.read(ref / "train/plan.json"))


def main(label):
    cgroup = Path("/sys/fs/cgroup") / Path("/proc/self/cgroup").read_text().strip().split(":")[-1].lstrip("/")
    limits = {k:(cgroup/k).read_text().strip() for k in ("memory.max", "memory.swap.max", "cpu.max")}
    cpus = sorted(os.sched_getaffinity(0))
    quota, period = map(int, limits["cpu.max"].split())
    assert 0 < int(limits["memory.max"]) <= 6*2**30 and limits["memory.swap.max"] == "0"
    assert quota <= 2*period and len(cpus) <= 2 and os.nice(0) == 15
    assert os.environ["JAX_PLATFORMS"] == "cpu" and os.environ["CUDA_VISIBLE_DEVICES"] == ""
    test = FullWidth()
    test.events = []
    sources = [Path(__file__), AUDIT/"plan.md", AUDIT/"run.sh", Path(old.__file__), Path(R.__file__), Path(R.tb.__file__)]
    sources.extend(R.tb.PRISTINE/"phasecoder_jax"/f for f in ("model_hparams.py", "phasecoder_model.py", "utils.py"))
    record = dict(installation=label, python=sys.executable, cgroup=cgroup.name, limits=limits, cpus=cpus,
                  nice=os.nice(0), disk_preflight=old.read(AUDIT/f"disk-{label}.json"),
                  packages={p:dict(version=metadata.version(p), location=str(metadata.distribution(p).locate_file("")))
                            for p in ("jax", "jaxlib", "flax", "optax", "numpy", "soundfile")},
                  source_sha256={str(p.relative_to(BASE)) if p.is_relative_to(BASE) else str(p):sha(p) for p in sources},
                  processes=test.events, tests=[])
    start = time.monotonic()
    try:
        with tempfile.TemporaryDirectory(dir=AUDIT, prefix=f"work-{label}-") as tmp:
            root = test.root = Path(tmp)
            os.environ.update(TMPDIR=tmp, XDG_CACHE_HOME=str(root/"cache"))
            fixture(root)
            record["fixture_sha256"] = {str(p.relative_to(root)):sha(p) for p in sorted(root.rglob("*")) if p.is_file()}
            for check in (test.test_interrupted_training, test.test_cutoff_commit, test.full_legacy, test.test_ring_restart):
                check()
                record["tests"].append(check.__name__)
            record["comparison"] = compare(root)
            record["scratch_bytes_apparent"] = sum(p.stat().st_size for p in root.rglob("*") if p.is_file())
        record["status"] = "exact"
    except BaseException:
        record.update(status="failed", error=traceback.format_exc())
        raise
    finally:
        record["elapsed_s"] = round(time.monotonic()-start, 3)
        record["cgroup_memory_peak_bytes"] = int((cgroup/"memory.peak").read_text())
        record["memory_events"] = dict(line.split() for line in (cgroup/"memory.events").read_text().splitlines())
        write(AUDIT/f"result-{label}.json", record)


if __name__ == "__main__":
    if sys.argv[1] == "worker":
        root, run, fault, minutes, cutoff = sys.argv[2:]
        worker(Path(root), run, fault, minutes, bool(int(cutoff)))
    else:
        main(sys.argv[1])
