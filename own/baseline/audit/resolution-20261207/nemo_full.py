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
folder = here / "nemo-full" / side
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
    def checked_update(**inputs):
        nonlocal index
        result = update(**inputs)
        if index == 0:
            capture = np.load(here / "nemo-stream" / side / "posterior.npy", allow_pickle=False)
            assert np.array_equal(result[1].float().cpu().numpy(), capture)
        index += 1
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
