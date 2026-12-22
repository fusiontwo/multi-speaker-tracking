from models.nemo import BUFFERS, Nemotron, n01
import json
import torch
from pathlib import Path
import numpy as np
from functools import partial


@torch.inference_mode()
def run():
    m = Nemotron(sdpa=False)
    native = m.m.encoder.forward_internal
    export = partial(native, for_export=True)
    x = n01()[:, 16000 * 120 : 16000 * 126]
    valid = {}
    for buf in BUFFERS:
        m.set_buffer(buf)
        m.m.encoder.forward_internal = native
        z = torch.from_numpy(x)
        mel, len0 = m.m.process_signal(z, torch.tensor([z.size(1)]))
        ref = m.m.forward_streaming(mel, len0, return_logits=True)
        m.m.encoder.forward_internal = export
        out = m.infer(x)
        t = (m.hop * 2 + m.future + 1) * 160
        assert 0 < t < x.shape[1]
        masked = x.copy()
        masked[:, t:] = np.random.default_rng(1).normal(size=x[:, t:].shape)
        pre = m.infer(x[:, :t])
        masked_out = m.infer(masked)
        for k in out:
            for cmp in [pre, masked_out]:
                np.testing.assert_array_equal(
                    out[k][:, : m.hop * 2], cmp[k][:, : m.hop * 2]
                )
        r = {}
        print("diff", buf, mel.shape, len0)
        for j, key in enumerate(("p", "logits", "activity")):
            delta = np.abs(ref[j][:, :600].cpu().numpy() - out[key])
            r[key] = {
                "max": float(delta.max()),
                "mean": float(delta.mean()),
                "before_tail_max": float(delta[:, : -m.hop - m.future].max()),
            }
            print(key, r[key], np.unravel_index(delta.argmax(), delta.shape))
        p = out["p"]
        r["changed_binary_slots"] = int(
            np.sum((ref[0][:, :600].numpy() > 0.5) != (p > 0.5))
        )
        r["prefix_exact_frames"] = m.hop * 2
        r["original_flexattention_vs_export_sdpa"] = True
        r["frame_shapes"] = {k: list(v.shape) for k, v in out.items()}
        np.testing.assert_allclose(p, 1 / (1 + np.exp(-out["logits"])), atol=1e-6)
        h = torch.from_numpy(out["h"])
        np.testing.assert_allclose(
            m.s.activity_head(h).numpy(), out["activity"], atol=1e-4
        )
        np.testing.assert_allclose(
            m.s.forward_speaker_logits(h).numpy(), out["logits"], atol=1e-4
        )
        valid[buf] = r
        Path("results/raw/nemo_check.json").write_text(
            json.dumps(valid, indent=2) + "\n"
        )


if __name__ == "__main__":
    run()
