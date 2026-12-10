"""Trace the Podcast prompt lengths back to the complete published WAVs and the released processor."""
import argparse
import concurrent.futures
import hashlib
import inspect
import io
import json
from pathlib import Path
import sys
import wave

import requests
import torch
from transformers import AutoProcessor
from moss_transcribe_diarize.inference_utils import build_transcription_messages, prepare_inputs

base = Path(__file__).resolve().parents[1]
root = (base / ".artifacts").resolve()
parser = argparse.ArgumentParser()
scope = parser.add_mutually_exclusive_group()
scope.add_argument("--pilot", action="store_true", help="Validate the full frontend for the first original episode only.")
scope.add_argument("--full-frontend", action="store_true", help="Run the release frontend on every remaining complete original WAV.")
args = parser.parse_args()
release = json.loads((base / "locks/moss-google.json").read_text())
score = json.loads((root / "outputs/moss-google/score.json").read_bytes())
inputs = {r["sample"]: r for r in score["inputs"]}
locked = {r["rfilename"].removeprefix("validation/"): r for r in release["files"] if r["rfilename"].endswith(".wav")}
assert len(inputs) == 25 and inputs.keys() == locked.keys()
first = min(inputs)


def audio_header(uid):
    entry = locked[uid]
    local = root / "data/moss-google/validation" / uid
    if local.is_file():
        with local.open("rb") as stream:
            header = stream.read(4096)
            stream.seek(0)
            assert hashlib.file_digest(stream, "sha256").hexdigest() == entry["lfs"]["sha256"]
    else:
        url = f"https://huggingface.co/datasets/{release['id']}/resolve/{release['sha']}/{entry['rfilename']}"
        with requests.get(url, headers={"Range": "bytes=0-4095"}, stream=True, timeout=40) as response:
            response.raise_for_status()
            if response.status_code == 206:
                assert response.headers["Content-Range"] == f"bytes 0-4095/{entry['size']}"
            else:
                assert response.status_code == 200 and int(response.headers["Content-Length"]) == entry["size"]
            header = response.raw.read(4096)
    with wave.open(io.BytesIO(header)) as wav:
        assert (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) == (1, 2, 16000)
        frames = wav.getnframes()
    end = header.index(b"data") + 8
    assert end + 2 * frames == entry["size"] and int.from_bytes(header[4:8], "little") + 8 == entry["size"]
    assert entry["lfs"]["sha256"] == inputs[uid]["audio_sha256"]
    return uid, (frames, hashlib.sha256(header[:end]).hexdigest())


processor = AutoProcessor.from_pretrained(root / "models/moss", trust_remote_code=True)
module = sys.modules[type(processor).__module__]
module_hash = hashlib.sha256(Path(inspect.getfile(type(processor))).read_bytes()).hexdigest()
assert module_hash == hashlib.sha256((root / "models/moss/processing_moss_transcribe_diarize.py").read_bytes()).hexdigest()
feature = processor.feature_extractor
assert feature.sampling_rate == 16000 and feature.n_samples == 480000
prompt = json.loads((base / "locks/moss-paper-prompts.json").read_text())["prompts"]["timestamps"]
uids = [first] if args.pilot else sorted(inputs)
with concurrent.futures.ThreadPoolExecutor(max_workers=3) as workers:
    headers = dict(workers.map(audio_header, uids))
rows = {}
for uid in uids:
    frames, header_sha = headers[uid]
    local = root / "data/moss-google/validation" / uid
    messages = build_transcription_messages(local, prompt)
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    lengths = [module._compute_audio_token_length(min(feature.n_samples, frames - start), feature, processor.audio_merge_size)
               for start in range(0, frames, feature.n_samples)]
    ids = processor._expand_audio_token(text, sum(lengths), max_length=131072)
    generation = inputs[uid]["generation"]
    assert hashlib.sha256(prompt.encode()).hexdigest() == generation["prompt_sha256"]
    assert len(ids) == generation["prompt_tokens"]
    serial = torch.tensor([ids], dtype=torch.long)
    row = dict(audio_sha256=inputs[uid]["audio_sha256"], wav_header_sha256=header_sha, frames=frames,
               chunks=len(lengths), audio_tokens=sum(lengths), last_chunk_audio_tokens=lengths[-1],
               expanded_prompt_tokens=len(ids), logged_prompt_tokens=generation["prompt_tokens"],
               full_input_ids_sha256=hashlib.sha256(serial.numpy().tobytes()).hexdigest())
    if args.pilot or (args.full_frontend and uid != first):
        actual = prepare_inputs(processor, messages, device=torch.device("cpu"))
        assert torch.equal(actual["input_ids"].cpu(), serial)
        assert actual["audio_feature_lengths"].cpu().tolist() == lengths
        features = actual["input_features"].contiguous().cpu()
        assert list(features.shape) == [len(lengths), feature.feature_size, feature.nb_max_frames]
        assert torch.isfinite(features).all() and features.dtype == torch.float32
        row["cpu_full_frontend_shape"] = list(features.shape)
        row["cpu_full_frontend_sha256"] = hashlib.sha256(memoryview(features.numpy()).cast("B")).hexdigest()
        del actual, features
    elif uid == first:
        pilot = (base / "evidence/inputs/moss-podcast-inputs-pilot.json").read_bytes()
        previous = json.loads(pilot)
        assert previous["dataset_revision"] == release["sha"] and previous["processor_sha256"] == module_hash
        assert row.items() <= previous["rows"][first].items()
        row["cpu_frontend_pilot_sha256"] = hashlib.sha256(pilot).hexdigest()
        if args.full_frontend:
            for field in ("cpu_full_frontend_shape", "cpu_full_frontend_sha256"):
                row[field] = previous["rows"][first][field]
    rows[uid] = row
    if args.full_frontend:
        print(uid, row["cpu_full_frontend_shape"], row["expanded_prompt_tokens"], flush=True)
name = "moss-podcast-frontends.json" if args.full_frontend else "moss-podcast-inputs" + ("-pilot" if args.pilot else "") + ".json"
result = dict(dataset_revision=release["sha"], processor_sha256=module_hash, recordings=len(rows),
              total_frames=sum(r["frames"] for r in rows.values()), chunks=sum(r["chunks"] for r in rows.values()), rows=rows)
(base / "evidence/inputs" / name).write_text(json.dumps(result, indent=2) + "\n")
print(name, len(rows), result["total_frames"], result["chunks"], flush=True)
