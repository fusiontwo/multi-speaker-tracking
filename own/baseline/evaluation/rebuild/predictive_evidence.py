"""Paired held-out MOSS log scores and greedy ASR under microphone and history interventions."""

import argparse
from collections import defaultdict
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import re
import time

import numpy as np
import soundfile as sf
import torch
from baselines.moss_transcribe_diarize.run import DEFAULT_PROMPT, ROOT, Transcriber
from evaluation.rebuild.context import SR, WINDOW, beam_channels
from moss_transcribe_diarize import parse_transcript
from moss_transcribe_diarize.inference_utils import build_transcription_messages

INSTRUCTION = (
    DEFAULT_PROMPT
    + "\nPrevious conversation text may be used as context. Transcribe only the current audio. Previous text:\n"
)


def cohort(manifest, roster):
    devices = {
        r["session"]: r
        for r in json.loads(roster.read_text())
        if r["recording"] == "mc_plaza_0"
    }
    sessions = {}
    for s in map(json.loads, manifest.open()):
        if (
            s["dataset"] == "notsofar"
            and s["split"] == "test"
            and s["session"] in devices
        ):
            r = next(r for r in s["recordings"] if r["recording"] == "mc_plaza_0")
            files = [Path(p) for p in r["audio_paths"]]
            if [str(p.relative_to(p.parents[1])) for p in files] != devices[
                s["session"]
            ]["channels"]:
                raise ValueError("Microphone order changed")
            sessions[s["session"]] = s, files
    if sessions.keys() != devices.keys() or len(devices) != 80:
        raise ValueError("Expected the 80 organizer-listed test meetings")
    return dict(sorted(sessions.items()))


def current_audio(files):
    channels = []
    for path in files:
        data, rate = sf.read(
            path, start=WINDOW * SR, frames=2 * WINDOW * SR, dtype="float32"
        )
        if rate != SR or data.shape != (2 * WINDOW * SR,):
            raise ValueError(path)
        channels.append(data)
    past, target = np.split(np.stack(channels, axis=1), 2)
    array, lags = beam_channels(past, target)
    return target[:, 0], array, lags


def reference(session):
    from evaluation.asr import without_markup

    turns = []
    for utt in session["utterances"]:
        words = [
            (clean, a, b)
            for word, a, b in utt.get("word_timing", [])
            if 60 <= (a + b) / 2 < 90 and (clean := without_markup(word).strip())
        ]
        if words:
            turns.append(
                (
                    max(0, words[0][1] - 60),
                    min(30, words[-1][2] - 60),
                    utt["speaker"],
                    " ".join(w for w, _, _ in words),
                )
            )
    parts = []
    spans = []
    ids = {}
    offset = 0
    for start, end, spk, text in sorted(turns):
        ids.setdefault(spk, len(ids) + 1)
        tag = f"[S{ids[spk]:02d}]"
        onset = f"[{start:.2f}]"
        parts.extend([onset, tag, text, f"[{end:.2f}]"])
        speaker_start = offset + len(onset)
        word_start = speaker_start + len(tag)
        spans.extend(
            [
                ("speaker", speaker_start + 2, word_start - 1),
                ("lexical", word_start, word_start + len(text)),
            ]
        )
        offset = word_start + len(text) + len(parts[-1])
    return "".join(parts), spans


def bundle(model, waves, literal=DEFAULT_PROMPT):
    messages = build_transcription_messages("unused.wav", literal)
    text = model.processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    return model.processor(
        text=[text] * len(waves),
        audio=waves,
        return_tensors="pt",
        audio_kwargs={"device": "cuda"},
    ).to(model.device)


@torch.inference_mode()
def decode(model, inputs, limit=512):
    with torch.autocast("cuda", dtype=model.dtype):
        result = model.model.generate(**inputs, max_new_tokens=limit, do_sample=False)
    texts = model.processor.tokenizer.batch_decode(
        result[:, inputs.input_ids.shape[1] :], skip_special_tokens=True
    )
    return [t.strip() for t in texts]


def write(row, path):
    stage = path.with_suffix(".partial")
    stage.write_text(json.dumps(row, ensure_ascii=False))
    stage.replace(path)


def prepare_histories(model, sessions, out):
    missing = [sid for sid in sessions if not (out / (sid + ".json")).is_file()]
    for i in range(0, len(missing), 4):
        ids = missing[i : i + 4]
        waves = []
        for sid in ids:
            wave, sr = sf.read(
                sessions[sid][1][0], start=30 * SR, frames=30 * SR, dtype="float32"
            )
            assert sr == SR and len(wave) == 30 * SR
            waves.append(wave)
        for sid, text in zip(ids, decode(model, bundle(model, waves)), strict=True):
            write(dict(session=sid, start=30, end=60, text=text), out / (sid + ".json"))
        print("history", ids[-1], flush=True)


def previous_tokens(tokenizer, text):
    plain = re.sub(r"\[(?:-?[\d.]+|S\d+)\]", " ", text)
    return tokenizer.encode(" ".join(plain.split()), add_special_tokens=False)


def with_context(inputs, history, end_token):
    # Insert explicit BPE IDs before the user-turn closing token. Both controls
    # have exactly the same number of past tokens and the same chat wrapper.
    ids = inputs.input_ids[0]
    end = int(torch.where(ids == end_token)[0][-1])
    suffix = ids.new_tensor(history)
    full = torch.cat((ids[:end], suffix, ids[end:])).unsqueeze(0)
    return dict(inputs) | dict(input_ids=full, attention_mask=torch.ones_like(full))


@torch.inference_mode()
def logscore(model, inputs, target, masks):
    ids = torch.cat((inputs["input_ids"], target.unsqueeze(0)), dim=1)
    with torch.autocast("cuda", dtype=model.dtype):
        logits = model.model(
            **(inputs | dict(input_ids=ids, attention_mask=torch.ones_like(ids))),
            logits_to_keep=target.numel() + 1,
            use_cache=False,
        ).logits[0, :-1]
    losses = torch.nn.functional.cross_entropy(
        logits.float(), target, reduction="none"
    ) / math.log(2)
    return {key: float(losses[indices].sum()) for key, indices in masks.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("roster", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--weights", type=Path, default=ROOT / "checkpoints/moss_transcribe_diarize"
    )
    parser.add_argument(
        "--decode",
        action="store_true",
        help="Also run free decoding for mono/array by empty, matched and unrelated 32-token arms.",
    )
    parser.add_argument(
        "--only",
        help="Repeat a selected test meeting while retaining the original negative-control pool",
    )
    parser.add_argument(
        "--histories",
        type=Path,
        help="Use an existing complete set of predicted histories for a replicate",
    )
    args = parser.parse_args()
    sessions = cohort(args.manifest, args.roster)
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    hist = args.histories or out / "history"
    if args.histories and any(
        not (hist / (sid + ".json")).is_file() for sid in sessions
    ):
        raise ValueError("Incomplete frozen prediction histories")
    hist.mkdir(parents=True, exist_ok=True)
    if args.only and args.only not in sessions:
        raise ValueError("Unknown meeting")
    model = Transcriber(args.weights)
    tok = model.processor.tokenizer
    prepare_histories(model, sessions, hist)
    past = {
        sid: previous_tokens(
            tok, json.loads((hist / (sid + ".json")).read_text())["text"]
        )
        for sid in sessions
    }
    ids = list(sessions)
    for i, sid in enumerate(ids):
        if args.only and args.only != sid:
            continue
        dest = out / (sid + ".json")
        if dest.exists() and (
            not args.decode or json.loads(dest.read_text()).get("decodes")
        ):
            continue
        session, files = sessions[sid]
        mono, array, lags = current_audio(files)
        gold, spans = reference(session)
        tokenized = tok(gold, add_special_tokens=False, return_offsets_mapping=True)
        target = torch.tensor(tokenized.input_ids, device=model.device)
        masks = defaultdict(list)
        for j, (a, b) in enumerate(tokenized.offset_mapping):
            for role, lo, hi in spans:
                if (role == "lexical" and lo <= a < b <= hi) or (
                    role == "speaker" and max(lo, a) < min(b, hi)
                ):
                    masks[role].append(j)
                    break
        other = ids[(i + 1) % len(ids)]
        n = min(32, len(past[sid]), len(past[other]))
        arms, decodes = {}, {}
        started = time.perf_counter()
        for label, wave in [("mono", mono), ("array", array)]:
            base = bundle(model, [wave], INSTRUCTION)
            for length in [0, 8, 32]:
                size = min(n, length)
                for source in ["empty"] if length == 0 else ["same", "unrelated"]:
                    h = past[sid if source == "same" else other][-size:] if size else []
                    inputs = with_context(
                        base, h, tok.convert_tokens_to_ids("<|im_end|>")
                    )
                    name = f"{label}_{source}_{length}"
                    arms[name] = logscore(model, inputs, target, masks)
        if args.decode:
            # Equal prompt lengths within each batch avoid padding differences.
            for sources in (["empty"], ["same", "unrelated"]):
                batch_waves = [wave for source in sources for wave in (mono, array)]
                batch = bundle(model, batch_waves, INSTRUCTION)
                input_rows = []
                names = []
                for source in sources:
                    size = 0 if source == "empty" else n
                    history = (
                        past[sid if source == "same" else other][-size:] if size else []
                    )
                    for label in ("mono", "array"):
                        item = with_context(
                            base, history, tok.convert_tokens_to_ids("<|im_end|>")
                        )
                        input_rows.append(item["input_ids"])
                        length = 0 if source == "empty" else 32
                        names.append(f"{label}_{source}_{length}")
                batch["input_ids"] = torch.cat(input_rows, dim=0)
                batch["attention_mask"] = torch.ones_like(batch["input_ids"])
                for key, text in zip(names, decode(model, batch), strict=True):
                    decodes[key] = dict(
                        text=text, segments=[asdict(s) for s in parse_transcript(text)]
                    )
        write(
            dict(
                session=sid,
                unrelated=other,
                history_tokens=n,
                reference_format="lexical_without_annotations_v2",
                reference_sha256=hashlib.sha256(gold.encode()).hexdigest(),
                waveform_sha256=[
                    hashlib.sha256(w.tobytes()).hexdigest() for w in (mono, array)
                ],
                lags=lags,
                counts={k: len(x) for k, x in masks.items()},
                bits=arms,
                decodes=decodes,
                seconds=time.perf_counter() - started,
            ),
            dest,
        )
        print("score", sid, flush=True)


if __name__ == "__main__":
    main()
