"""Measure the native waveform objective on the previously sealed physical source swaps."""
import hashlib
import json
import math
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
EQUAL = HERE.parent
sys.path.insert(0, str(EQUAL))
import run as panel
from src.training import network_TACDeFTAN2 as native


def loss_terms(config, mix, estimate, target, mask):
    win = config["win"]
    hop = win // 2
    pcm = native.masked_pcm_loss(mix, estimate, target, mask, win, hop)
    spatial = native.spatial_fidelity_losses(
        estimate, target, mask, win, hop,
        smoothing_frames=config["coherence_smoothing_frames"],
        energy_floor_db=config["spatial_energy_floor_db"],
        eps=config["spatial_loss_eps"],
    )
    return torch.stack((pcm, config["ipd_loss_weight"] * spatial["ipd_loss"],
                        config["coherence_loss_weight"] * spatial["coherence_loss"]))


def measure(config, mix, waves, images, mask, j):
    requested = images[j:j+1]
    opposite = images[1-j:2-j]
    direction = requested - opposite
    estimate = waves[j]
    amount = torch.tensor(0.0, requires_grad=True)
    def at(y):
        return loss_terms(config, mix, y, requested, mask)
    terms = at(estimate + amount * direction)
    derivatives = [float(torch.autograd.grad(v, amount, retain_graph=True)[0]) for v in terms]
    total_derivative = float(torch.autograd.grad(sum(terms), amount)[0])
    assert abs(total_derivative - sum(derivatives)) < 2e-5 * max(1, sum(map(abs, derivatives)))
    with torch.no_grad():
        values = terms.detach()
        assert torch.equal(values, at(estimate + 0 * direction))
        endpoints = [at(candidate) for candidate in (requested, opposite, waves[1-j])]
        differences = []
        for epsilon in (0.001, 0.0003):
            delta = at(estimate + epsilon * direction) - at(estimate - epsilon * direction)
            differences.append((delta / (2*epsilon)).tolist())
        assert np.isfinite([*derivatives, total_derivative, *np.ravel(differences)]).all()
        return dict(requested_image= endpoints[0].tolist(), opposite_image=endpoints[1].tolist(),
                    requested_cue=values.tolist(), opposite_cue=endpoints[2].tolist(),
                    derivative=derivatives, total_derivative=total_derivative, central=differences,
                    exact_target_preferred=bool(endpoints[0].sum() < endpoints[1].sum()),
                    cue_preferred=bool(values.sum() < endpoints[2].sum()),
                    targetward=total_derivative < 0 and all(sum(d) < 0 for d in differences))


def main():
    assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(20261203)
    cfg_path = panel.dc.RUN / "run/config.json"
    assert panel.dc.sha(cfg_path.read_bytes()) == panel.read(panel.dc.OUT)["config_sha256"]
    cfg = panel.read(cfg_path)
    params = cfg["model_params"]
    assert all(params[k] == 0 for k in ("si_snr_loss_weight", "waveform_loss_weight", "spatial_loss_weight"))
    assert (params["act_loss_weight"], params["ipd_loss_weight"], params["coherence_loss_weight"]) == (.1,.15,.03)
    ds = panel.dc.LibriSpeechTSEDataset(**cfg["test_data"], random_seed=20261203, return_source_components=True)
    ds.set_epoch(0)
    rows = []
    scenes = panel.dc.make_scenes(ds)
    torch.set_num_threads(1)
    for i, (_, sources, mask, *rest) in enumerate(scenes):
        power = sources[:, 0].double().square().mean(dim=1)
        for db in (-9, 0, 9):
            images = sources.clone()
            images[1] *= math.sqrt(float(power[0] / power[1])) * 10**(db/20)
            mix = ((images[0] + images[1]) + images[2])[None]
            for model in (("corrected",) if db else ("corrected", "85.pt", "hold3")):
                key = f"{model}-{i:02d}-{db}"
                receipt = panel.read(EQUAL / (key + ".json"))
                binding = receipt["binding"]
                assert binding["mix_sha"] == panel.digest(mix)
                assert binding["reference_sha"] == [panel.digest(t) for t in images]
                waves = [torch.from_numpy(np.load(EQUAL / (key + f"-{j}.npy"), allow_pickle=False)) for j in (0,1)]
                for j, wave in enumerate(waves):
                    assert panel.digest(wave) == receipt["cues"][j]["sha"] and wave.shape == mix.shape
                    scores = panel.np_scores(wave.numpy(), images.numpy())
                    np.testing.assert_allclose(scores, receipt["cues"][j]["si_snr"], rtol=0, atol=1e-8)
                    row = measure(params, mix, waves, images, mask, j)
                    level = "equal" if db == 0 else ("quiet" if (j == 0) == (db > 0) else "loud")
                    rows.append(dict(scene=i, model=model, db=db, target=j, level=level,
                                     selected=bool(scores[j] > scores[1-j]), wave=panel.digest(wave), **row))
    assert len(rows) == 160
    groups = defaultdict(list)
    for r in rows:
        groups[(r["model"], r["level"], r["selected"])].append(r)
    summary = {f'{m}/{level}/{selected}':dict(n=len(group),
               exact=sum(r["exact_target_preferred"] for r in group),
               cue=sum(r["cue_preferred"] for r in group), targetward=sum(r["targetward"] for r in group))
               for (m,level,selected),group in groups.items()}
    case = summary["corrected/quiet/False"]
    controls = all(r["exact_target_preferred"] for r in rows)
    panel.write(HERE / "result.json", dict(terms=["PCM","0.15 IPD","0.03 coherence"], summary=summary,
                controls=controls, common_targetward_on_quiet_errors=controls and 4*case["targetward"]>=3*case["n"],
                source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest()
                               for p in (HERE/"registration.md", Path(__file__), Path(native.__file__), cfg_path)},
                rows=rows))
    assert not torch.cuda.is_initialized()

if __name__ == "__main__":
    main()
