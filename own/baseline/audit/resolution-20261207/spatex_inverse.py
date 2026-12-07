"""Measure native and real-spectrum inverse paths on the same decoder output and mixtures."""
import argparse
import hashlib
import json
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / "followup-20261205"))
import batch_eight as release

parser = argparse.ArgumentParser()
parser.add_argument("device", choices=("cpu", "cuda"))
parser.add_argument("--amp", action="store_true")
parser.add_argument("--release-scorer", action="store_true", help="also run the published per-pair torch dITD function")
parser.add_argument("--groups", type=int, default=63, help="Number of eight-scene groups from each complete 500-scene manifest")
parser.add_argument("--cross-residuals", action="store_true", help="cross the actual AMP spectra and inverse batch sizes on residual lag differences")
args = parser.parse_args()
assert 1 <= args.groups <= 63 and (not args.amp or args.device == "cuda")
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
if args.device == "cuda":
    release.set_tf32(torch)
    torch.cuda.set_per_process_memory_fraction(.75)
dest = here / "spatex-inverse" / (args.device + ("-amp" if args.amp else "-fp32"))
dest.mkdir(parents=True, exist_ok=True)
subsets = sorted(p.name for p in (release.score.DATA / "extracted").iterdir() if p.is_dir())
assert len(subsets) == 7
istft = torch.istft


def infer(model, items, capture=None):
    batch = release.array_agnostic_collate_fn(items)
    mix, target, en, cue, mask, xyz, meta = release.unpack_batch(batch, args.device)
    projected = []
    padded, rest = model.pad_signal(mix * mask[:, :, None])
    std = model._masked_std(padded, mask)
    assert model.global_gain_head is None
    def paired(z, **kw):
        assert kw["n_fft"] % 2 == 0 and z.shape[1] == kw["n_fft"] // 2 + 1
        proper = z.clone(memory_format=torch.preserve_format)
        proper.imag[:, 0] = 0
        proper.imag[:, -1] = 0
        y = istft(proper, **kw)
        y = y[:, model.hop:-(rest + model.hop)].reshape_as(mix) * std * mask[:, :, None]
        projected.append(y)
        if capture is not None:
            capture.update(spectrum=proper.detach().cpu(), kwargs=kw, rest=rest, scale=std, mask=mask, hop=model.hop)
        return istft(z, **kw)
    with torch.inference_mode(), torch.autocast(args.device, enabled=args.amp), patch.object(torch, "istft", paired):
        wave = model(mix, None, en, cue, mic_mask=mask, mic_xyz=xyz)
    assert len(projected) == 1 and torch.isfinite(wave).all() and torch.isfinite(projected[0]).all()
    release_scores = {}
    if args.release_scorer:
        for name, estimate in (("native",wave),("projected",projected[0])):
            release_scores[name] = release._spatial_metric_values(
                release.itd_gccphat, estimate.float(), target.float(), mask, release.score.FS)
    ret = []
    for i, info in enumerate(meta):
        active = mask[i].bool()
        audio = [w[i, active].float().cpu().numpy() for w in (target, wave, projected[0])]
        pairs = np.triu_indices(int(active.sum()), 1)
        lags = [release.score.independently_score(x, pairs) for x in audio]
        target_lag = lags[0][0]
        ests = {}
        for name, x, (lag, ties, _) in zip(("native","projected"), audio[1:], lags[1:]):
            ests[name] = dict(lag=lag.tolist(), tie_count=int(ties.sum()),
                              ditd_us=float(125 * np.abs(lag - target_lag).mean()),
                              waveform_sha256=hashlib.sha256(x.tobytes()).hexdigest())
            if release_scores:
                ests[name]["release_ditd_us"] = release_scores[name][i]
        ret.append((dict(uid=str(info["sample_id"]).zfill(6), active_channels=int(active.sum()),
                         truth=target_lag.tolist(), **ests), audio[1], audio[2]))
    return ret


def evaluate(subset):
    n = 10 if subset.startswith("10") else 9 if subset.startswith("9") else 8
    variant = "spatex_variable" + (f"_budget{n}" if n > 8 else "")
    cfg = release.score.TREE / "experiments" / variant / "config.json"
    options = release.read(cfg)["test_data"]
    ds = release.SavedTSETestset(str(release.score.get_subset_path(subset)), max_n_mics=n,
                                 **{k: options[k] for k in ("alpha","d_model","azim_type")})
    assert len(ds) == 500 and len(set(ds.indices)) == 500
    model = None
    for start in range(0,min(8 * args.groups, len(ds)),8):
        output = dest / f"{subset}-{start:03d}.json"
        previous = json.loads(output.read_text()) if output.exists() else None
        if previous:
            assert [r["uid"] for r in previous["scenes"]] == ds.indices[start:start + 8]
            if not args.release_scorer or "release_ditd_us" in previous["scenes"][0]["b1"]["native"]:
                continue
        if model is None:
            model = release.load_model(str(cfg), str(release.score.TREE / "checkpoints/spatex_variable.pt"), args.device).eval()
        items = [ds[i] for i in range(start,min(start + 8, len(ds)))]
        batched = infer(model,items)
        results = []
        for idx, item in enumerate(items):
            single, = infer(model,[item])
            group = batched[idx]
            assert single[0]["uid"] == group[0]["uid"] == ds.indices[start + idx]
            assert single[0]["truth"] == group[0]["truth"]
            results.append(dict(uid=single[0]["uid"], b1=single[0], batched=group[0],
                                waveform_max_abs_b1_vs_group={k:float(np.max(abs(single[j]-group[j])))
                                    for k,j in (("native",1),("projected",2))}))
        if previous:
            # Verify all pre-existing waveforms and signed lags before adding the release scores.
            import copy
            prior_fields = copy.deepcopy(results)
            for scene in prior_fields:
                for batch in ("b1","batched"):
                    for variant in ("native","projected"):
                        del scene[batch][variant]["release_ditd_us"]
            assert previous["scenes"] == prior_fields
        tmp=output.with_suffix(".pending")
        tmp.write_text(json.dumps(dict(subset=subset,batch=len(items),scenes=results,torch=str(torch.__version__),
                                       cuda=torch.version.cuda,precision=dest.name,config=str(cfg),
                                       checkpoint=release.score.CKPT_SHA), separators=(",",":")))
        tmp.replace(output)

if __name__ == "__main__":
    if args.cross_residuals:
        assert args.amp and not args.release_scorer
        sys.path.insert(0,str(here))
        from spatex_amp_cross import run
        run(release, infer, dest, subsets)
    else:
        for subset in subsets:
            evaluate(subset)
