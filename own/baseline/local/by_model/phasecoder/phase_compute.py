"""Trace the released 6M encoder using fvcore after a four-output check against JAX."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[2]
AUDIT = BASE / "audit/priority-20261210"


def export(path):
    sys.path.insert(0, str(HERE))
    import phase_replay as replay
    import jax
    from flax import nnx

    model = replay.evaluation.pv.Model()
    _, state = nnx.split(model.model)
    tensors = {}
    for keys, leaf in jax.tree_util.tree_flatten_with_path(state)[0]:
        name = "/".join(str(key.key) for key in keys[:-1])
        tensors[name] = np.asarray(leaf)
    assert len(tensors) == 95
    arrays = {"state_digest": model.state_digest, **tensors}
    recs = json.loads((AUDIT / "phase-locata-moving.json").read_bytes())["records"]
    rec = next(k for k in sorted(recs) if recs[k]["frames"] >= 40)
    wave, _, _, coords, info = replay.evaluation.rs.load_recording(
        replay.evaluation.locata_source(rec), rec
    )
    arrays.update(recording=rec, audio_sha256=info["files_sha256"]["audio_array_benchmark2.wav"])
    for c in (2, 4, 8):
        audio = wave[:160000, :c].reshape(40, 4000, c)
        feat = np.asarray(model.features(audio))
        mic = model.embeddings(coords[:c]).astype("float32")
        native = model.checkpoint_utils.eval_step(model.model, feat, mic)
        arrays[f"features_{c}"] = feat
        arrays[f"mics_{c}"] = mic
        for n, v in zip(("azimuth", "distance", "elevation", "embedding"), native, strict=True):
            arrays[f"{n}_{c}"] = np.asarray(v)
    model.check_checkpoint_unchanged()
    np.savez(path, **arrays)


def build_encoder(z):
    import torch
    from torch import nn
    from torch.nn import functional as F

    def tensor(name):
        return torch.tensor(z[name], dtype=torch.float32)

    def linear(name):
        bias = tensor(name + "/bias").flatten()
        weight = tensor(name + "/kernel").reshape(-1, len(bias)).T.contiguous()
        module = nn.Linear(weight.shape[1], weight.shape[0])
        module.load_state_dict({"weight": weight, "bias": bias})
        return module

    def layer_norm(name):
        norm = nn.LayerNorm(256, eps=1e-6)
        norm.load_state_dict({"weight": tensor(name + "/scale"), "bias": tensor(name + "/bias")})
        return norm

    class Block(nn.Module):
        def __init__(self, i):
            super().__init__()
            prefix = f"transformer_block_list/{i}/"
            for key in ("query", "key", "value", "out"):
                setattr(self, key, linear(prefix + "attention/" + key))
            self.first = linear(prefix + "dense_1")
            self.second = linear(prefix + "dense_2")
            self.norm1 = layer_norm(prefix + "layer_norm_1")
            self.norm2 = layer_norm(prefix + "layer_norm_2")

        def forward(self, x):
            def heads(layer):
                return layer(x).reshape(x.size(0), x.size(1), 4, 256).transpose(1, 2)

            q, k, v = heads(self.query), heads(self.key), heads(self.value)
            scores = (q / 16.0) @ k.transpose(-1, -2)
            attended = (scores.softmax(-1) @ v).transpose(1, 2).reshape(x.size(0), x.size(1), 1024)
            x = self.norm1(x + self.out(attended))
            return self.norm2(x + self.second(F.relu(self.first(x))))

    class Encoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.cls = nn.Parameter(tensor("cls_tokens"))
            self.register_buffer("pos", tensor("sin_embeddings/pe"))
            self.register_buffer("frame_pos", tensor("sin_embedding_layer_frames/pe"))
            self.projection = linear("proj_layer")
            self.blocks = nn.ModuleList(Block(i) for i in range(5))
            self.d1, self.d2 = linear("dense_1"), linear("dense_2")
            self.heads = nn.ModuleList(linear("dense_" + k) for k in ("azimuth", "dist", "elevation"))

        def forward(self, features, mic):
            b, t, _, _ = features.shape
            c = mic.shape[0]
            mag, phase = features.chunk(2, dim=-1)
            x = torch.cat((mag, phase), dim=2).transpose(2, 3).reshape(b, t * c, 258)
            # The public encoder repeats each geometry embedding t times before adding it to frame-major tokens.
            x = self.projection(x) + mic.repeat_interleave(t, dim=0)
            x = torch.cat((self.cls.expand(b, -1, -1), x), dim=1)
            frame_pos = torch.cat(
                (self.frame_pos[:, :1], self.frame_pos[:, 1 : t + 1].repeat_interleave(c, dim=1)), dim=1
            )
            x = x + frame_pos + self.pos[:, : 1 + t * c]
            for block in self.blocks:
                x = block(x)
            hidden = F.relu(self.d2(F.relu(self.d1(x[:, 0]))))
            return tuple(head(hidden).softmax(-1) for head in self.heads) + (hidden,)

    return Encoder().eval()


def profile(path):
    import torch
    import fvcore
    from fvcore.nn import FlopCountAnalysis

    with np.load(path, allow_pickle=False) as z, torch.inference_mode():
        torch.set_num_threads(2)
        model = build_encoder(z)
        parameters = sum(p.numel() for p in model.parameters())
        assert parameters == 6138437
        result = dict(
            parameters=parameters,
            checkpoint_state=str(z["state_digest"]),
            torch=torch.__version__,
            fvcore=fvcore.__version__,
            audio_sha256=str(z["audio_sha256"]),
            recording=str(z["recording"]),
            scope="Encoder only, forty independent 250 ms windows = 10 s, FP32. JAX and PyTorch receive identical official STFT and microphone features. fvcore counts fused multiply-add as one operation. Hardware latency and memory are not measured.",
            conditions={},
        )
        for c, paper in ((2, 8.50), (4, 16.87), (8, 33.60)):
            inputs = tuple(torch.from_numpy(z[f"{k}_{c}"]) for k in ("features", "mics"))
            errors = {}
            for name, value in zip(
                ("azimuth", "distance", "elevation", "embedding"), model(*inputs), strict=True
            ):
                pred = value.numpy()
                ref = z[f"{name}_{c}"]
                np.testing.assert_allclose(pred, ref, rtol=0.001, atol=0.001)
                errors[name] = dict(max_absolute=float(np.max(np.abs(pred - ref))))
                if name != "embedding":
                    errors[name]["argmax_changed"] = int(
                        np.count_nonzero(pred.argmax(1) != ref.argmax(1))
                    )
            count = (
                FlopCountAnalysis(model, inputs)
                .unsupported_ops_warnings(False)
                .uncalled_modules_warnings(False)
            )
            operators = dict(count.by_operator())
            result["conditions"][c] = dict(
                paper_gflops=paper,
                measured_gflops=count.total() / 1e9,
                linear_only_gflops=operators["linear"] / 1e9,
                operators=operators,
                unsupported=dict(count.unsupported_ops()),
                output_checks=errors,
            )
    target = AUDIT / "phase-table2-fvcore.json"
    pending = target.with_suffix(".pending")
    pending.write_text(json.dumps(result, indent=2) + "\n")
    pending.replace(target)


def profile_comparator():
    import torch
    import fvcore
    from fvcore.nn import FlopCountAnalysis

    sys.path.insert(0, str(HERE))
    import phase_comparator as comparator

    model, pin = comparator.load_model()
    torch.set_num_threads(2)
    rec = json.loads((AUDIT / "phase-table2-fvcore.json").read_bytes())["recording"]
    evaluation = comparator.replay.evaluation
    wave, _, _, coords, info = evaluation.rs.load_recording(evaluation.locata_source(rec), rec)
    assert len(wave) >= 160000
    result = {
        "upstream_commit": pin["commit"],
        "checkpoint_sha256": pin["checkpoint_sha256"],
        "fvcore": fvcore.__version__,
        "torch": torch.__version__,
        "recording": rec,
        "audio_sha256": info["files_sha256"]["audio_array_benchmark2.wav"],
        "scope": "Official GI-DOAEnet PM continuous forward with its STFT. Ten seconds as specified by PhaseCoder; one second as in the GI repository profiling example. GRU is unsupported by fvcore.",
        "conditions": {},
    }
    with torch.inference_mode():
        for c, paper in ((2, 2.65), (4, 4.65), (8, 8.67)):
            runs = {}
            for seconds in (1, 10):
                audio = torch.from_numpy(np.ascontiguousarray(wave[: 16000 * seconds, :c].T))[None]
                pos = torch.tensor(coords[:c], dtype=torch.float32)[None]
                trace = (
                    FlopCountAnalysis(model, (audio, pos))
                    .unsupported_ops_warnings(False)
                    .uncalled_modules_warnings(False)
                )
                runs[seconds] = dict(
                    gflops=trace.total() / 1e9,
                    operators=dict(trace.by_operator()),
                    unsupported=dict(trace.unsupported_ops()),
                )
            result["conditions"][c] = dict(paper_gflops=paper, by_duration_s=runs)
    target = AUDIT / "phase-table2-comparator.json"
    temp = target.with_suffix(".pending")
    temp.write_text(json.dumps(result, indent=2) + "\n")
    temp.replace(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", type=Path, help=argparse.SUPPRESS)
    parser.add_argument(
        "--gi-comparator",
        action="store_true",
        help="Trace the official GI-DOAEnet model from the same table",
    )
    parser.add_argument(
        "--fvcore-path", type=Path, help="optional directory containing fvcore and its dependencies"
    )
    args = parser.parse_args()
    if args.export:
        export(args.export)
    else:
        if args.fvcore_path:
            sys.path.insert(0, str(args.fvcore_path))
        if args.gi_comparator:
            profile_comparator()
            sys.exit()
        with tempfile.TemporaryDirectory() as tmp:
            fixture = Path(tmp) / "reference.npz"
            env = dict(os.environ, CUDA_VISIBLE_DEVICES="", JAX_PLATFORMS="cpu")
            subprocess.run(
                [BASE / ".artifacts/env/phasecoder/bin/python", "-IB", __file__, "--export", fixture],
                check=True,
                env=env,
            )
            profile(fixture)
