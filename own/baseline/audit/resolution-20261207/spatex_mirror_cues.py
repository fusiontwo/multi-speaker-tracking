"""Change only the requested direction to its physical mirror on the frozen four-mic line."""
import hashlib
from pathlib import Path
import sys

import numpy as np
import torch

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here))
from spatex_crossed_scenes import ds, f, s


@torch.inference_mode()
def compare(scene, model, dataset, bearings, native):
    rows = []
    original = [dataset._get_azim_vector(a) for a in bearings]
    mirror = [dataset._get_azim_vector((180-a) % 360) for a in bearings]
    assert all(torch.equal(cue, stored) for cue, stored in zip(original, scene["cues"][:2], strict=True))
    for saved in native:
        level, quiet = saved["level"], saved["quiet_target"]
        b, images = f.batch(scene, 0, level, False, False)
        mix, _, en, _, mask, xyz, _ = ds.unpack_batch(b, "cpu")
        assert not xyz[0, mask[0].bool(), 1:].any()
        references = images[:,0].double().numpy()
        row = dict(level=level, quiet=quiet, gpu_native_choices=saved["chosen"][:2])
        for label, cues in (("actual",original), ("mirror",mirror)):
            scores, waves = [], []
            for cue in cues:
                prediction = model(mix, None, en, cue[None], mic_mask=mask, mic_xyz=xyz)
                wave = prediction[0,0].double().numpy()
                scores.append([float(f.si_snr(wave, ref)) for ref in references])
                waves.append(hashlib.sha256(wave.tobytes()).hexdigest())
            assert np.isfinite(scores).all()
            choices = np.argmax(scores, axis=1).tolist()
            row[label] = dict(choices=choices, quiet_hit=choices[quiet]==quiet,
                              both=choices==[0,1], si_snr=scores, waves=waves)
        rows.append(row)
    return rows


def main():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    cfg = s.read(s.CFG)
    assert cfg["model_params"]["cue_mode"] == "doa_only"
    meta = s.read(s.HERE/"preflight.json")
    controls = s.read(here/"spatex-linear-array.json")
    directory = here/"spatex-mirror-cues"
    directory.mkdir(exist_ok=True)
    ck = f.OUT.parent/"matched-supervision/single/levels/checkpoint.pt"
    model = f.net.Net(**cfg["model_params"]).cpu().eval()
    summary = {}
    for split, key, part, seed in (("train","gate","train",230),("dev","validation","val",42)):
        scenes = f.scene_table(key, meta)
        data = ds.LibriSpeechTSEDataset(**cfg[part+"_data"], random_seed=seed)
        scored_path = here/"spatex-crossed-scenes"/f"{split}_room-{split}_speech.json"
        prior = s.read(scored_path)
        for tag in ("single_adam_3400", "variable_epoch_85"):
            if tag=="single_adam_3400":
                assert s.sha(ck) == prior["checkpoint_sha256"]
                state = torch.load(ck, map_location="cpu", weights_only=False)
                assert state["global_step"]==3400
                weights = state["model"]
                checkpoint = prior["checkpoint_sha256"]
            else:
                state = s.get_pt(s.TREE/"checkpoints/spatex_variable.pt", s.RELEASE)
                weights = state["model_state_dict"]
                checkpoint = s.RELEASE
            model.load_state_dict(weights)
            del state, weights
            binding = dict(script=s.sha(Path(__file__)), native_scores=s.sha(scored_path),
                           checkpoint=checkpoint, manifest=s.sha(s.HERE/"preflight.json"), torch=str(torch.__version__))
            rows = []
            for i, scene in enumerate(scenes):
                path = directory/f"{split}-{tag}-{i:02d}.json"
                if not path.exists():
                    native = [r for r in prior["results"][tag]["rows"] if r["scene"]==i]
                    assert [r["level"] for r in native] == [-9,9]
                    bearings = prior["origins"][i]["actual_azimuths"]
                    values = compare(scene, model, data, bearings, native)
                    s.dump(path,dict(binding=binding, scene=i, angles=bearings, rows=values))
                record = s.read(path)
                assert record["binding"] == binding and record["scene"] == i
                for row in record["rows"]:
                    rows.append(dict(row, different=controls["splits"][split]["rows"][i]["distinct_lags"]))
            assert len(rows)==32
            results = {}
            for group, subset in (("all",rows), ("different_direct_lags",[r for r in rows if r["different"]]),
                                  ("same_direct_lags",[r for r in rows if not r["different"]])):
                results[group] = dict(requests=len(subset),
                    cpu_gpu_native_equal=sum(r["actual"]["choices"]==r["gpu_native_choices"] for r in subset),
                    changed_source_pair=sum(r["actual"]["choices"]!=r["mirror"]["choices"] for r in subset),
                    **{k:{v:sum(r[k][v] for r in subset) for v in ("both","quiet_hit")} for k in ("actual","mirror")})
            summary[f"{split}-{tag}"] = results
    s.dump(directory/"complete.json",summary)


if __name__=="__main__":
    main()
