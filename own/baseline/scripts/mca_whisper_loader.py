"""Load the organizer's Whisper weights directly into native FP32 parameter storage."""
from contextlib import contextmanager
import json
from pathlib import Path
import sys
from unittest.mock import patch


def load_checked(whisper, path, device, heads):
    import torch

    checkpoint = torch.load(path, mmap=True, weights_only=True, map_location="cpu")
    with torch.device(device):
        model = whisper.Whisper(whisper.ModelDimensions(**checkpoint["dims"]))
    weights = checkpoint["model_state_dict"]
    model.load_state_dict(weights, strict=True)
    model.set_alignment_heads(heads)
    model = model.to(device)
    # Compare on CPU in bounded rows. All floating-point weights in this release
    # can be represented exactly in the constructor's original FP32 storage.
    with torch.no_grad():
        for name, parameter in model.state_dict().items():
            flat = parameter.reshape(-1)
            source = weights[name].reshape(-1)
            if flat.shape != source.shape:
                raise ValueError(f"Unexpected checkpoint shape for {name}")
            for start in range(0, flat.numel(), 1 << 20):
                stop = start + (1 << 20)
                if not torch.equal(flat[start:stop].cpu(), source[start:stop].to(flat.dtype)):
                    raise ValueError(f"Loaded model differs from organizer checkpoint at {name}")
    return model


@contextmanager
def organizer_loader(device="cuda"):
    from experiments.notsofar_native_whisper import WHISPER
    from scripts.notsofar_whisper_asset import CACHE
    dependencies = Path(".runtime/native_whisper").resolve()
    with patch.object(sys, "path", [str(WHISPER), str(dependencies), *sys.path]):
        import whisper
    if Path(whisper.__file__).resolve() != (Path(WHISPER)/"whisper/__init__.py").resolve():
        raise ValueError("Unexpected Whisper package")
    def load(name, device=None):
        if name != "large-v3" or device != "cpu":
            raise ValueError("Unexpected organizer Whisper loader invocation")
        return load_checked(whisper, CACHE/"large-v3.pt", target, whisper._ALIGNMENT_HEADS[name])
    target = device
    with patch.object(whisper, "load_model", load):
        yield


def verify(root, output):
    import tempfile
    from evaluation.io import digest, read_jsonl
    from experiments.notsofar_adapted_separation import native_asr
    from scripts.notsofar_whisper_asset import HASH
    cfg = json.loads((root/"protocol.json").read_text())
    old = root/"rttm_asr/separated"
    rows = read_jsonl(old/"inputs.jsonl")[:12]
    if len(rows) != 12:
        raise ValueError("Incomplete verification roster")
    output.mkdir(parents=True,exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="repeat.", dir=output))
    with organizer_loader(cfg["device"]):
        native_asr([Path(r["file"]) for r in rows], [r["speaker"] for r in rows], work,
                   cfg["session"]+"_"+cfg["recording"], cfg)
    receipts = []
    for i, row in enumerate(rows):
        before = old/f"recognized_{i}.json"
        after = work/before.name
        a, b = [json.loads(p.read_text()) for p in (before, after)]
        if a["wav_sha256"] != row["sha256"] or any(a[k] != b[k] for k in ("source_sha256","wav_sha256","words")):
            raise ValueError(f"Different transcript or word timestamps for {row['file']}")
        receipts.append(dict(audio=row["sha256"], before=digest(before), after=digest(after), words=len(a["words"])))
    if not sum(r["words"] for r in receipts):
        raise ValueError("No recognized speech in verification")
    proof = dict(release_sha256=HASH, loader_sha256=digest(__file__), repeat=work.name, crops=receipts,
                 native_transcripts_and_timestamps_equal=True)
    (output/"verified.json").write_text(json.dumps(proof,indent=2)+"\n")


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("original",type=Path)
    p.add_argument("output",type=Path)
    args = p.parse_args()
    verify(args.original, args.output)
