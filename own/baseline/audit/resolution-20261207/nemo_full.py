"""Full 16-recording paired precision control with the registered native frontend partitions."""
import hashlib
import json
import os
from pathlib import Path
import runpy
import sys

import numpy as np
import soundfile as sf
import torch
from nemo.collections.asr.models import SortformerEncLabelModel
from nemo.collections.asr.parts.utils.transcribe_utils import read_and_maybe_sort_manifest

here = Path(__file__).resolve().parent
root = here.parents[1]
side = sys.argv[1]
stack = {"A": "cu13", "B": "cu12"}[side]
original = root / f".artifacts/outputs/nemo-official-{stack}-sdm-0.32"
stable = os.environ.get("NEMO_FULL_STABLE_KERNELS") == "1"
folder = here / ("nemo-stable-full" if stable else "nemo-full") / side
folder.mkdir(parents=True, exist_ok=True)
os.chdir(folder)
argv = json.loads((original / "command.json").read_text())
manifest = original / "audio.jsonl"
if not Path("audio.jsonl").exists():
    Path("audio.jsonl").symlink_to(manifest.resolve())
rows = read_and_maybe_sort_manifest(str(manifest), try_sort=True)
ids = [Path(r["audio_filepath"]).stem for r in rows]
first = json.loads((here / "nemo-stream" / side / "trace.json").read_text())
assert ids == first["ids"] and len(ids) == 16
torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False


def common_gelu(x):
    z = x.double()
    return (.5 * z * torch.erfc(-z / (2. ** .5))).to(x.dtype)


def test_batch(model):
    lengths = [round(16000 * r["duration"]) for r in rows]
    assert model.streaming_mode and not model.training and model.max_batch_dur == 3000
    for module in model.modules():
        if isinstance(module, torch.nn.GELU):
            assert module.approximate == "none"
            module.forward = common_gelu

    class RecordingSlices:
        # The upstream duration-bound frontend selects and preprocesses these same slices.
        shape = (len(rows), max(lengths))

        def __getitem__(self, index):
            batch, samples = index
            size = samples.stop
            selected = rows[batch]
            wave = torch.zeros((len(selected), size), dtype=torch.float32, device=model.device)
            for i, row in enumerate(selected):
                count = lengths[batch.start + i]
                with sf.SoundFile(row["audio_filepath"]) as source:
                    assert source.samplerate == 16000 and source.channels == 1
                    source.seek(round(row["offset"] * 16000))
                    pos = 0
                    for block in source.blocks(blocksize=262144, frames=count, dtype="float32"):
                        wave[i, pos:pos + len(block)].copy_(torch.from_numpy(block))
                        pos += len(block)
                    assert pos == count
            return wave

    def preprocess(audio_signal, audio_signal_length):
        return model.oom_safe_feature_extraction(RecordingSlices(), audio_signal_length)

    update = model.forward_streaming_step
    index = 0
    if stable:
        sys.path.insert(0, str(here))
        from nemo_cache_precision import install_kernels
        sys.path.insert(0, str(here.parent / "completion-20261203/nemotron"))
        from first_chunk import leaves
        install_kernels(model, lambda: index >= 1, stable_head=True)
        measured = json.loads((here / "nemo-conv-cache" / side / "cache.json").read_bytes())

    # A checkpoint contains only this installation's own stream state, outputs, and RNG.
    # Rebuild the frontend normally and verify the physical input at the restart point.
    output_name = "nemo-stable-full-control" if stable else "nemo-joint-precision-control"
    ck = root / ".artifacts/outputs" / output_name / side / "stream.pt"
    ck.parent.mkdir(parents=True, exist_ok=True)
    binding = dict(script=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), side=side,
                   trace=first["first_posterior"]["sha256"], torch=str(torch.__version__),
                   manifest=hashlib.sha256(manifest.read_bytes()).hexdigest(), native_command=argv)
    if stable:
        binding["kernels"] = hashlib.sha256((here / "nemo_cache_precision.py").read_bytes()).hexdigest()
        binding["prefix"] = measured["final_posterior"]["sha256"]
    saved = torch.load(ck, weights_only=False) if ck.exists() else None
    # The original GELU/reduction-only run has the same native operations and state layout.
    if saved is not None and not stable and saved["binding"]["script"] == "2158103a8d452ae57428953c687d095d497956410c81d00e42541c9d1cafff7a":
        saved["binding"] = dict(saved["binding"], script=binding["script"])
    if saved is not None and saved["binding"] != binding:
        raise ValueError("Saved stream is from a different run")
    def signal_hash(inputs):
        raw=inputs["processed_signal"].detach().contiguous().view(torch.uint8).cpu().numpy()
        return hashlib.sha256(raw.tobytes()).hexdigest()
    def checked_update(**inputs):
        nonlocal index, saved
        if saved is not None and index + 1 <= saved["updates"]:
            index += 1
            if index == saved["updates"]:
                assert signal_hash(inputs) == saved["input_sha256"]
                torch.set_rng_state(saved["cpu_rng"])
                torch.cuda.set_rng_state(saved["gpu_rng"])
                result=saved["result"]
                saved=None
                return result
            return inputs["streaming_state"], inputs["total_preds"]
        result = update(**inputs)
        if index == 0:
            capture = np.load(here / "nemo-stream" / side / "posterior.npy", allow_pickle=False)
            assert np.array_equal(result[1].float().cpu().numpy(), capture)
        index += 1
        if stable and index == len(measured["rows"]):
            assert leaves(result[0], torch) == measured["rows"][-1]["state"]
            assert leaves(result[1], torch) == measured["final_posterior"]
            Path("prefix-verified.json").write_text(json.dumps(dict(updates=index, posterior=binding["prefix"])))
        if index % 256 == 0:
            pending=ck.with_suffix(".pending")
            torch.save(dict(binding=binding, updates=index, result=result, input_sha256=signal_hash(inputs),
                            cpu_rng=torch.get_rng_state(), gpu_rng=torch.cuda.get_rng_state()),pending)
            pending.replace(ck)
            progress = Path("progress.pending")
            progress.write_text(json.dumps(dict(committed=index,checkpoint=str(ck))))
            progress.replace("progress.json")
        return result

    model.forward_streaming_step = checked_update
    model.process_signal = preprocess
    preds = model.forward(audio_signal=None, audio_signal_length=torch.tensor(lengths, device=model.device))
    model.preds_total_list = list(torch.split(preds.detach().cpu(), 1))
    key = lambda x: hashlib.sha256(x.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
    Path("posterior.json").write_text(json.dumps(dict(updates=index, recordings={
        uid: dict(shape=list(x.shape), dtype=str(x.dtype), sha256=key(x))
        for uid, x in zip(ids, model.preds_total_list)}), indent=2))


SortformerEncLabelModel.test_batch = test_batch
sys.argv = [argv[1]] + [("out_preds_tensors=null" if a.startswith("out_preds_tensors=")
                        else "out_rttm_dir=" + str(folder / "rttm") if a.startswith("out_rttm_dir=")
                        else a) for a in argv[2:]]
Path("command.json").write_text(json.dumps(sys.argv, indent=2))
runpy.run_path(argv[1], run_name="__main__")
