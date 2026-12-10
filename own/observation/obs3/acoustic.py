"""Single-channel enrollment, nested crops and paired interference experiments."""

import argparse
import json
import sys
from collections import defaultdict

import numpy as np
import soundfile as sf
import torch
import torchaudio

from controls import DURATIONS, SIRS, mix, stems, crop_start, paired_crop
from language import RESULTS, records, rows
from manifest import HERE, PROPOSAL, FS

ASSETS = HERE / "assets"
MODELS = ("ecapa", "eres2netv2", "resnet293", "wavlm")
for path in (ASSETS, ASSETS / "3D-Speaker", ASSETS / "wespeaker"):
    sys.path.insert(0, str(path))


class Embedder:
    def __init__(self, name, device):
        self.name = name
        self.device = device
        if name == "ecapa":
            from speechbrain.inference.speaker import EncoderClassifier

            base = PROPOSAL / "acoustic-only/checkpoint"
            self.net = EncoderClassifier.from_hparams(
                source=str(base),
                savedir=str(ASSETS / "ecapa"),
                overrides={"pretrained_path": str(base)},
                run_opts={"device": device},
            )
        elif name == "wavlm":
            from unispeech_speaker.ecapa_tdnn import ECAPA_TDNN_SMALL
            from pathlib import Path

            base = Path.home() / ".cache/torch/hub/checkpoints/WavLM-Large.pt"
            self.net = ECAPA_TDNN_SMALL(feat_dim=1024, feat_type="wavlm_large", config_path=str(base))
            weights = torch.load(
                ASSETS / "wavlm_large_finetune.pth", weights_only=False, map_location="cpu"
            )["model"]
            weights.pop("loss_calculator.projection.weight")  # Training speaker classifier.
            self.net.load_state_dict(weights, strict=True)
        elif name == "eres2netv2":
            from speakerlab.models.eres2net.ERes2NetV2 import ERes2NetV2

            self.net = ERes2NetV2(feat_dim=80, embedding_size=192)
            self.net.load_state_dict(
                torch.load(ASSETS / "eres2netv2.ckpt", weights_only=True, map_location="cpu")
            )
        elif name == "resnet293":
            # Load the published encoder independently of the optional CLI VAD.
            import types

            package = types.ModuleType("wespeaker")
            package.__path__ = [str(ASSETS / "wespeaker/wespeaker")]
            sys.modules["wespeaker"] = package
            from wespeaker.models.resnet import ResNet293

            self.net = ResNet293(feat_dim=80, embed_dim=256, pooling_func="TSTP", two_emb_layer=False)
            weights = torch.load(ASSETS / "resnet293.pt", weights_only=True, map_location="cpu")
            weights.pop("projection.weight", None)  # Training-only VOX class projection.
            self.net.load_state_dict(weights, strict=True)
        self.net.to(device).eval()

    @torch.inference_mode()
    def __call__(self, waves):
        x = torch.from_numpy(np.stack(waves)).float().to(self.device)
        if x.shape[1] < 4000:
            x = torch.nn.functional.pad(x, (0, 4000 - x.shape[1]))
        if self.name == "ecapa":
            e = self.net.encode_batch(x, normalize=False).squeeze(1)
        elif self.name == "wavlm":
            e = self.net(x)
        else:
            if self.name == "resnet293":
                x = x * (2**15)
            features = []
            for w in x:
                f = torchaudio.compliance.kaldi.fbank(
                    w[None],
                    num_mel_bins=80,
                    dither=0.0,
                    sample_frequency=16000,
                    window_type="hamming" if self.name == "resnet293" else "povey",
                )
                features.append(f - f.mean(0))
            e = self.net(torch.stack(features))
            if isinstance(e, tuple):
                e = e[-1]
        if not torch.isfinite(e).all() or not torch.all(e.norm(dim=-1) > 0):
            raise ValueError("Invalid embedding")
        return torch.nn.functional.normalize(e, dim=-1).cpu().numpy()


def unit(x):
    return x / max(1e-12, np.linalg.norm(x))


def recorded(net, out):
    truth = {r["uid"]: r for r in rows("scoring_key")}
    target = rows("targets")
    en = rows("enrollment")
    for m, meta in records().items():
        if meta["role"] not in ("dev", "test"):
            continue
        wav, sr = sf.read(meta["channels"][0], dtype="float32")
        assert sr == FS
        by_spk = defaultdict(list)
        for r in en:
            if r["meeting"] == m:
                by_spk[r["speaker"]].append(net([wav[r["lo"] : r["hi"]]])[0])
        ids = sorted(by_spk)
        profiles = np.stack([unit(np.mean(by_spk[s], axis=0)) for s in ids])
        for t in target:
            if t["meeting"] != m:
                continue
            x = wav[t["lo"] : t["hi"]]
            scores = net([x])[0] @ profiles.T
            base = dict(uid=t["uid"], meeting=m, split=meta["role"], model=net.name)
            out.write(
                json.dumps(
                    dict(
                        **base,
                        kind="meeting",
                        pred=ids[scores.argmax()],
                        scores=dict(zip(ids, map(float, scores))),
                    )
                )
                + "\n"
            )
            if len(x) < 4 * FS or len(truth[t["uid"]]["active"]) != 1:
                continue
            for sec in DURATIONS:
                n = round(sec * FS)
                offsets = [0, (len(x) - n) // 2, len(x) - n]
                for anchor, s in zip(
                    ("start", "middle", "end"), net([x[i : i + n] for i in offsets]) @ profiles.T
                ):
                    out.write(
                        json.dumps(
                            dict(**base, kind="crop", anchor=anchor, duration=sec, pred=ids[s.argmax()])
                        )
                        + "\n"
                    )


def interference(net, out):
    profiles = {}
    for pair in rows("pairs"):
        if pair["split"] not in ("dev", "test"):
            continue
        data = stems(pair)
        ids = pair["candidates"]
        anchor, occupancy = paired_crop(pair)
        for s in ids:
            path = pair["enrollment"][s]
            if path not in profiles:
                x, sr = sf.read(path, dtype="float32")
                assert sr == FS
                profiles[path] = net([x])[0]
        matrix = np.stack([profiles[pair["enrollment"][s]] for s in ids])
        for sec in DURATIONS:
            n = round(sec * FS)
            start = crop_start(n, anchor)
            waves = [mix(data, 30, sir, sec, anchor)[0][:, 0] for sir in SIRS]
            waves.extend(data[key][start : start + n, 0] for key in ("30", "strong"))
            for k, v in zip([*SIRS, "weak_only", "strong_only"], net(waves) @ matrix.T):
                scores = dict(zip(ids, map(float, v)))
                out.write(
                    json.dumps(
                        dict(
                            pair=pair["pair"],
                            split=pair["split"],
                            model=net.name,
                            kind="mix",
                            duration=sec,
                            start=start,
                            coactive_fraction=occupancy[sec],
                            sir=k,
                            weak=pair["weak"],
                            strong=pair["strong"],
                            margin=scores[pair["weak"]] - scores[pair["strong"]],
                            scores=scores,
                        )
                    )
                    + "\n"
                )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+", choices=MODELS)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--redo-mixes", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(2)
    for name in args.models:
        net = Embedder(name, args.device)
        for name_part, fn in [("meeting", recorded), ("interference", interference)]:
            dst = RESULTS / f"acoustic-{name}-{name_part}.jsonl"
            if dst.exists() and not (args.redo_mixes and name_part == "interference"):
                continue
            tmp = dst.with_suffix(".tmp")
            with tmp.open("w") as out:
                fn(net, out)
            tmp.replace(dst)
            print(dst, flush=True)
        del net
        torch.cuda.empty_cache()
