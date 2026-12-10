"""Single-file CPU inference with the locally installed research checkpoints."""
import argparse
from collections import deque
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

BASE = Path(__file__).resolve().parents[2]
ART = (BASE / ".artifacts").resolve()
ENVIRONMENTS = {
    "community": "community", "diarizen": "diarizen-gpu", "diarizen-v2": "diarizen-gpu",
    "lseend": "lseend", "nemotron": "nemotron-official-cu13",
    "phasecoder": "phasecoder", "spatex": "spatex", "dicow": "dicow", "dixtral": "dixtral",
}
LATENCIES = {  # chunk, right context, FIFO, update period (80 ms units)
    "30.4": (340, 40, 40, 300), "1.04": (9, 4, 264, 222),
    "0.64": (6, 2, 264, 222), "0.32": (3, 1, 264, 222),
}


def arguments():
    parser = argparse.ArgumentParser(prog="python3 -m research_baseline.inference", description=__doc__,
                                     epilog="DiCoW and Dixtral also accept official dataset names for cutset evaluation. "
                                            "See own/baseline/README.md for the model contracts.")
    models = parser.add_subparsers(dest="model", required=True)
    for model in ENVIRONMENTS:
        p = models.add_parser(model)
        p.add_argument("audio", type=Path, help="input WAV")
        suffix = {"spatex": ".wav", "phasecoder": ".csv", "dicow": ".json", "dixtral": ".json"}.get(model, ".rttm")
        p.add_argument("output", type=Path, help=f"new {suffix} output file")
        if suffix == ".rttm":
            p.add_argument("--clip-to-audio", action="store_true",
                           help="intersect native speaker turns with the WAV before exporting RTTM")
        channels = "+" if model in ("phasecoder", "spatex") else 1
        p.add_argument("--uma16-channels", type=int, nargs=channels,
                       metavar="INDEX", help="select zero-based hardware channels in this order")
        if model in ("phasecoder", "spatex"):
            p.add_argument("--geometry", required=True, type=Path, help="JSON with ordered mic_xyz in metres")
        if model == "spatex":
            p.add_argument("--azimuth", required=True, type=float, help="static target angle in degrees, +y toward +x")
            p.add_argument("--attention-groups", type=int, help="compute this many independent attention groups at once on CPU")
        if model == "phasecoder":
            p.add_argument("--speech-decision", choices=("argmax", "binary-presence"), default="argmax",
                           help="38-class native decision or summed directional probability versus no-source")
            p.add_argument("--gain", choices=["raw", "causal"], default="causal",
                           help="native signal level or frozen research gain (default: causal)")
        if model == "nemotron":
            p.add_argument("--latency", choices=LATENCIES, default="30.4", help="input buffer in seconds")
        if model == "lseend":
            p.add_argument("--max-speakers", type=int,
                           help="speaker slots passed to the native decoder (default: released AMI inference config)")
            p.add_argument("--frontend", choices=("wav", "kaldi-file"), default="wav",
                           help="use the release's WAV frontend or its whole-meeting Kaldi file frontend")
            p.add_argument("--oracle-sad-segments", type=Path, metavar="SEGMENTS",
                           help="apply release oracle SAD from a Kaldi segments file keyed by WAV stem")
            p.add_argument("--oracle-sad-context", action="store_true",
                           help="research variant using the nearest confident frame within the same speech interval")
            p.add_argument("--streaming", action="store_true", help="decode with the release's recurrent frame-by-frame encoder")
        if model == "dicow":
            p.add_argument("--respect-frame-mask", action="store_true",
                           help="use the valid frame mask for singleton long-form decoding (research variant)")
        if model in ("dicow", "dixtral"):
            p.add_argument("--activity-rttm", type=Path, required=True, help="speaker activity for this WAV")
            p.add_argument("--conditioning", choices=("oracle", "estimated"), required=True)
    argv = sys.argv[1:]
    # An option with nargs="+" otherwise consumes a WAV path following the indices.
    # Keep both "model --uma16-channels ... input output" and the trailing option form.
    selector = "--uma16-channels"
    if argv[:1] in (["phasecoder"], ["spatex"]) and selector in argv:
        start = argv.index(selector)
        end = start + 1
        while end < len(argv) and argv[end].lstrip("+-").isdigit():
            end += 1
        argv = argv[:start] + argv[end:] + argv[start:end]
    args = parser.parse_args(argv)
    if getattr(args, "oracle_sad_context", False) and args.oracle_sad_segments is None:
        parser.error("--oracle-sad-context requires --oracle-sad-segments")
    return args


def validate_float_samples(path, stream, channels):
    formats = {"pcm_f32le": "<f4", "pcm_f64le": "<f8", "pcm_f32be": ">f4", "pcm_f64be": ">f8"}
    dtype = formats.get(stream.get("codec_name"))
    if dtype is None:
        return
    import numpy as np

    # Inspect the source values before resampling or converting them to integer PCM.
    # Copying the selected audio stream preserves NaNs and infinities in the WAV.
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-i", path, "-map", "0:a:0", "-c:a", "copy", "-f", "data", "-"]
    count = stream["channels"]
    frame_bytes = count * np.dtype(dtype).itemsize
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as decode:
        while raw := decode.stdout.read(8192 * frame_bytes):
            if len(raw) % frame_bytes:
                raise ValueError("incomplete floating-point WAV frame")
            samples = np.frombuffer(raw, dtype=dtype).reshape(-1, count)
            if channels is not None:
                samples = samples[:, channels]
            if not np.isfinite(samples).all():
                raise ValueError("WAV contains non-finite samples in an input channel")
        if decode.wait():
            raise ValueError(f"cannot read floating-point WAV samples from {path}")


def prepare_audio(args, work):
    probe = subprocess.run([
        "ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries",
        "format=format_name:stream=codec_name,channels,sample_rate,duration_ts", "-of", "json", args.audio,
    ], capture_output=True, text=True)
    if probe.returncode:
        raise ValueError(f"cannot read input WAV: {probe.stderr.strip() or args.audio}")
    header = json.loads(probe.stdout)
    if header.get("format", {}).get("format_name") != "wav" or not header.get("streams"):
        raise ValueError("expected a nonempty WAV")
    stream = header["streams"][0]
    samples = int(stream.get("duration_ts", 0))
    count, source_rate = stream["channels"], int(stream["sample_rate"])
    if samples <= 0:
        raise ValueError("expected a nonempty WAV")
    rate = 8000 if args.model in ("lseend", "spatex") else 16000
    channels = getattr(args, "uma16_channels", None)
    if channels:
        if count != 16 or source_rate != 16000:
            raise ValueError("--uma16-channels requires a 16-channel, 16 kHz recording")
        if len(set(channels)) != len(channels) or not all(0 <= i < 16 for i in channels):
            raise ValueError("UMA16 channel indices must be distinct and between 0 and 15")
        if args.model == "spatex" and (not 2 <= len(channels) <= 8 or samples < 512):
            raise ValueError("SPATEX needs 2–8 selected channels and at least 512 UMA16 samples")
        if args.model == "phasecoder" and not 3 <= len(channels) <= 8:
            raise ValueError("PhaseCoder needs 3–8 selected UMA16 channels")
        validate_float_samples(args.audio, stream, channels)
        mapping = "|".join(f"c{i}=c{source}" for i, source in enumerate(channels))
        filters = f"pan={len(channels)}c|{mapping}"
        codec = "pcm_f32le" if args.model == "phasecoder" and stream["codec_name"].startswith("pcm_f") else "pcm_s32le"
        if rate == 8000:
            filters += ",aresample=8000:resampler=soxr"
            codec = "pcm_f32le" if args.model == "spatex" else "pcm_s16le"
        selected = work / "selected" / (args.audio.stem + ".wav")
        selected.parent.mkdir()
        subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-i", args.audio, "-af", filters,
                        "-c:a", codec, selected], check=True)
        return selected, len(channels)
    if source_rate != rate:
        raise ValueError(f"{args.model} requires {rate} Hz audio")
    if args.model == "spatex":
        if not 2 <= count <= 8 or samples < 256:
            raise ValueError("SPATEX requires a prepared 2–8 channel scene of at least 256 samples")
    elif args.model == "phasecoder":
        if not 3 <= count <= 8:
            raise ValueError("PhaseCoder requires a prepared 3–8 channel scene or 3–8 selected UMA16 channels")
    elif count != 1:
        raise ValueError(f"unexpected channel count for {args.model}; supply prepared audio or --uma16-channels")
    validate_float_samples(args.audio, stream, None)
    return args.audio, count


def lseend_features(audio, config, frontend):
    import soundfile as sf
    import torch
    from datasets.feature import extract_fbank, splice, stft, transform

    size = config["feat"]["win_length"]
    hop = config["feat"]["hop_length"]
    stride = config["subsampling"]
    if frontend == "wav":
        return extract_fbank(str(audio), context_size=config["context_recp"], input_transform=config["feat_type"],
                             frame_size=size, frame_shift=hop, subsampling=stride)
    # The released Kaldi file reader uses float64 and requests complete subsampling intervals.
    with sf.SoundFile(str(audio)) as source:
        extent = len(source) // (hop * stride) * (hop * stride)
        if not extent:
            raise ValueError("Kaldi file inference requires at least one complete subsampling interval")
        pcm = source.read(extent, dtype="float64")
    features = transform(stft(pcm, size, hop), config["feat_type"])
    return torch.from_numpy(splice(features, config["context_recp"])[::stride]).float()


def lseend_oracle_activity(post, segments, recording):
    """Apply the released AMI 10 ms label alignment and 100 ms decoder decision."""
    import math
    import numpy as np

    # Sample the union of half-open segments at frames 0, 10, 20, ...
    speech = np.zeros(len(post), dtype=bool)
    have_rows = found = False
    with segments.open() as source:
        for line in source:
            if not line.strip():
                continue
            have_rows = True
            _, rec, begin, end = line.split()
            if rec != recording:
                continue
            start, stop = float(begin), float(end)
            if not (math.isfinite(start) and math.isfinite(stop) and 0 <= start < stop):
                raise ValueError(f"invalid oracle SAD interval for {recording}")
            found = True
            first, last = (round(t * 8000 / 80) for t in (start, stop))
            speech[(first + 9) // 10:(last + 9) // 10] = True
    if have_rows and not found:
        raise ValueError(f"no oracle SAD segments for {recording}")
    active = (post > 0.5) & speech[:, None]
    missing = speech & ~active.any(axis=1)
    active[missing, post[missing].argmax(axis=1)] = True
    return active


def lseend_context_activity(post, hyp):
    """Use the nearest confident speaker posterior in the same continuous speech island."""
    import numpy as np

    out = hyp.copy()
    voice = hyp.any(1)
    restore = voice & ~(post > .5).any(1)
    edges = np.flatnonzero(np.diff(voice.astype(int), prepend=0, append=0))
    for start, end in zip(edges[::2], edges[1::2], strict=True):
        weak = np.flatnonzero(restore[start:end]) + start
        strong = np.flatnonzero(~restore[start:end]) + start
        if not len(weak) or not len(strong):
            continue
        right = np.searchsorted(strong, weak).clip(0,len(strong)-1)
        left = (np.searchsorted(strong, weak)-1).clip(0,len(strong)-1)
        earlier, later = strong[left], strong[right]
        # For the ends of an island the only available neighbour lies on one side.
        nearest = np.where(abs(weak-earlier) <= abs(later-weak), earlier, later)
        out[weak] = False
        out[weak, post[nearest].argmax(1)] = True
    assert np.array_equal(out.sum(1), hyp.sum(1))
    return out


def diarization(args, audio, work):
    uid = audio.stem
    if any(c.isspace() for c in uid):
        raise ValueError("RTTM requires a WAV recording ID without whitespace")
    if args.model == "nemotron":
        from nemo.collections.asr.models import SortformerEncLabelModel
        from nemo.collections.asr.parts.utils.speaker_utils import labels_to_rttmfile

        model = SortformerEncLabelModel.restore_from(str(ART / "models/nemotron/Nemotron-3-Diarization.nemo"),
                                                     map_location="cpu", strict=False).eval()
        s = model.sortformer_modules
        s.chunk_len, s.chunk_right_context, s.fifo_len, s.spkcache_update_period = LATENCIES[args.latency]
        s.spkcache_len = 264
        model._check_streaming_parameters()
        labels, = model.diarize(audio=[str(audio)], batch_size=1)
        return Path(labels_to_rttmfile(labels, uid, work))

    output = work / "diarization"
    if args.model == "lseend":
        import h5py
        import hyperpyyaml
        import torch
        from lseend_ami import SOURCE, load_model

        cfg = hyperpyyaml.load_hyperpyyaml((SOURCE / "conf/spk_onl_conformer_retention_enc_dec_nonautoreg_ami_infer.yaml").read_text())
        d = cfg["data"]
        speaker_slots = d["max_speakers"] if args.max_speakers is None else args.max_speakers
        if speaker_slots < 1:
            raise ValueError("--max-speakers must be positive")
        features = lseend_features(audio, d, args.frontend)
        with torch.inference_mode():
            model = load_model(cfg)
            capacity = model.dec.pos_enc.pe.shape[1] - 2
            if speaker_slots > capacity:
                raise ValueError(f"--max-speakers exceeds the decoder capacity of {capacity}")
            if args.streaming:
                from streaming_infer_dia import build_streaming_cnn, streaming_predict
                device = torch.device("cpu")
                cnn = build_streaming_cnn(model, device)
                logits = streaming_predict(model, cnn, features, speaker_slots + 2, device)
            else:
                predictions, _, _ = model.test([features], [len(features)], speaker_slots + 2)
                logits = predictions[0]
            post = logits[:, 1:-1].sigmoid()
        if post.shape != (len(features), speaker_slots) or not torch.isfinite(post).all():
            raise ValueError("invalid LS-EEND speaker posteriors")
        with h5py.File(work / (uid + ".h5"), "w") as store:
            values = post.numpy()
            if args.oracle_sad_segments is not None:
                active = lseend_oracle_activity(values, args.oracle_sad_segments, uid)
                values = lseend_context_activity(values, active) if args.oracle_sad_context else active
            store["T_hat"] = values
        subprocess.run([sys.executable, "-B", BASE / "research_baseline/lseend_to_rttm.py", work, output], check=True)
    else:
        subprocess.run([sys.executable, "-B", BASE / "recipes/ami.py", args.model, "smoke", output,
                        "--smoke-file", audio], check=True)
    return output / (uid + ".rttm")


def clip_rttm(source, destination, frames, sample_rate):
    """Keep unmodified RTTM rows byte-for-byte and drop only activity past the last sample."""
    from decimal import Decimal

    end = Decimal(frames) / sample_rate
    with source.open("rb") as lines, destination.open("xb") as out:
        for line in lines:
            fields = line.split()
            if not fields or fields[0] != b"SPEAKER":
                out.write(line)
                continue
            start, duration = (Decimal(v.decode("ascii")) for v in fields[3:5])
            if not start.is_finite() or not duration.is_finite() or start < 0 or duration <= 0:
                raise ValueError(f"invalid native RTTM interval: {fields[3:5]}")
            if start >= end:
                continue
            if start + duration > end:
                fields[4] = format(end - start, "f").encode("ascii")
                line = b" ".join(fields) + b"\n"
            out.write(line)


def coordinates(geometry, count):
    import numpy as np

    xyz = np.asarray(geometry.get("mic_xyz"), dtype=np.float64)
    if xyz.shape != (count, 3) or not np.isfinite(xyz).all():
        raise ValueError("expected one finite XYZ row per selected microphone")
    return xyz


def grouped_attention(forward, size):
    """Keep the full token sequence and all microphones in each co-attention call."""
    import torch

    def grouped(x, coattention_context=None):
        if coattention_context is None:
            if x.shape[0] <= size:
                return forward(x)
            return torch.cat([forward(part) for part in x.split(size)], dim=0)
        count = coattention_context["n_groups"]
        if count <= size:
            return forward(x, coattention_context=coattention_context)
        b, m = coattention_context["batch_size"], coattention_context["n_mics"]
        groups = x.reshape(b, m, count, *x.shape[1:])
        parts = []
        for part in groups.split(size, dim=2):
            context = dict(coattention_context, n_groups=part.shape[2])
            output = forward(part.flatten(0, 2), coattention_context=context)
            parts.append(output.reshape(b, m, part.shape[2], *output.shape[1:]))
        return torch.cat(parts, dim=2).flatten(0, 2)

    return grouped


def extract_target(args, audio, work, geometry):
    import math
    import soundfile as sf
    import spatex_research_20261130 as spatex
    import torch

    if not math.isfinite(args.azimuth):
        raise ValueError("SPATEX requires a finite oracle azimuth")
    if args.attention_groups is not None and args.attention_groups < 1:
        raise ValueError("--attention-groups must be a positive integer")
    x, rate = sf.read(audio, dtype="float32", always_2d=True)
    xyz = coordinates(geometry, x.shape[1])
    mask = torch.tensor(geometry["mic_mask"]) if "mic_mask" in geometry else None
    sys.path.insert(0, str(spatex.TREE))
    model = spatex.load(torch, "cpu")
    if args.attention_groups is not None:
        from src.training.network_DeFTAN2 import Attention
        layers = [m for m in model.modules() if isinstance(m, Attention)]
        if not layers:
            raise ValueError("SPATEX model has no supported attention layers")
        for layer in layers:
            layer.forward = grouped_attention(layer.forward, args.attention_groups)
    y = spatex.extract(model, torch.from_numpy(x.T), torch.from_numpy(xyz), args.azimuth, mask)
    if y.T.shape != x.shape or not torch.isfinite(y).all():
        raise ValueError("invalid SPATEX output waveform")
    path = work / "target.wav"
    sf.write(path, y.T.numpy(), rate, subtype="FLOAT")
    return path


def localize(args, audio, work, geometry, channels):
    import csv
    import numpy as np
    sys.path.append(str(BASE / "by_model/phasecoder"))
    from phase_decode import presence_counts
    import phasecoder_research_20261130 as phase
    from phasecoder_paperfaithful_20261202 import check_frozen_gain

    if "mic_mask" in geometry:
        raise ValueError("PhaseCoder uses all selected microphone coordinates")
    xyz = coordinates(geometry, channels)
    if np.all(xyz == xyz[0]):
        raise ValueError("PhaseCoder requires spatially distinct microphone positions")
    design = check_frozen_gain()["design"] if args.gain == "causal" else None
    model = phase.pv.Model()
    embeddings = model.embeddings(xyz)
    history = deque(maxlen=design["M_frames"] + 1) if design else None
    path = work / "azimuth.csv"
    command = ["ffmpeg", "-nostdin", "-loglevel", "error", "-i", audio, "-f", "f32le", "-"]
    with path.open("w", newline="") as f, subprocess.Popen(command, stdout=subprocess.PIPE) as decoder:
        rows = csv.writer(f)
        rows.writerow(["start_s", "end_s", "class", "azimuth_deg", "gain_db"])
        sample_bytes = channels * np.dtype("<f4").itemsize
        frame_bytes = phase.FRAME * sample_bytes
        i = 0
        try:
            while pcm := decoder.stdout.read(frame_bytes):
                if len(pcm) % sample_bytes:
                    raise ValueError("incomplete multichannel PCM sample")
                frame = np.frombuffer(pcm, dtype="<f4").reshape(-1, channels)
                if not np.isfinite(frame).all():
                    raise ValueError("expected finite waveform")
                if len(frame) < phase.FRAME:
                    break
                gain = 0.0
                if design:
                    history.append(phase.frame_powers(frame, 1)[0])
                    gain = phase.causal_gain_db(np.asarray(history), design["G_max_db"])[-1]
                features = model.features(frame[None] * np.float32(10 ** (gain / 20)))
                post = np.asarray(model.checkpoint_utils.eval_step(model.model, features, embeddings)[0])
                if post.shape != (1, 38) or not np.isfinite(post).all():
                    raise ValueError("invalid PhaseCoder azimuth posteriors")
                label = post.argmax()
                if args.speech_decision == "binary-presence":
                    label = post[0, :37].argmax() if presence_counts(post)[0] else phase.NO_SOURCE
                angle = "" if label == phase.NO_SOURCE else phase.pv.GRIDS["signed"](label)
                rows.writerow([i * 0.25, (i + 1) * 0.25, label, angle, gain])
                i += 1
        finally:
            decoder.stdout.close()
        if decoder.wait():
            raise ValueError("FFmpeg failed to decode the input waveform")
        if not i:
            raise ValueError("PhaseCoder requires at least 4000 samples")
    return path


def main():
    args = arguments()
    args.audio = args.audio.absolute()
    output = args.output.absolute()
    if os.path.lexists(output):
        raise FileExistsError(f"output already exists: {output}")
    if hasattr(args, "geometry"):
        args.geometry = args.geometry.absolute()
    if hasattr(args, "activity_rttm"):
        args.activity_rttm = args.activity_rttm.resolve(strict=True)
    sys.path.insert(0, str(BASE / "recipes"))
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        work = Path(tmp)
        os.chdir(work)
        audio, channels = prepare_audio(args, work)
        if hasattr(args, "geometry"):
            geometry = json.loads(args.geometry.read_text())
            if not isinstance(geometry, dict):
                raise ValueError('expected a geometry object containing "mic_xyz"')
            if args.uma16_channels and geometry.get("uma16_channels", args.uma16_channels) != args.uma16_channels:
                raise ValueError("UMA16 channel order differs from the geometry file")
            if args.model == "phasecoder":
                result = localize(args, audio, work, geometry, channels)
            else:
                result = extract_target(args, audio, work, geometry)
        elif args.model in ("dicow", "dixtral"):
            sys.path.insert(0, str(BASE))
            if args.model == "dicow":
                from research_baseline.inference.dicow_recording import transcribe
                result = transcribe(audio, args.activity_rttm, args.conditioning, work, ART,
                                    respect_frame_mask=args.respect_frame_mask)
            else:
                from research_baseline.inference.dixtral_recording import run as transcribe
                # The release loads custom model code from its pinned HF snapshot.
                os.environ["HF_MODULES_CACHE"] = str(work / "hf-modules")
                transcript = transcribe(audio, args.activity_rttm, conditioning=args.conditioning)
                result = work / "transcript.json"
                result.write_text(json.dumps(transcript, ensure_ascii=False, indent=2) + "\n")
        else:
            result = diarization(args, audio, work)
            if args.clip_to_audio:
                import soundfile as sf

                info = sf.info(audio)
                bounded = work / "bounded" / (audio.stem + ".rttm")
                bounded.parent.mkdir()
                clip_rttm(result, bounded, info.frames, info.samplerate)
                result = bounded
        os.link(result, output)  # Publish only a complete file. Concurrent calls cannot overwrite it.
    print(output)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError) as exc:
        sys.exit(str(exc))
