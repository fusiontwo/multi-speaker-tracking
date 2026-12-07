"""Move one physical speaker along a ray while crossing distance and the local source normalization."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

here = Path(__file__).resolve().parent
root = here.parents[1]
sys.path.insert(0,str(root/"recipes/phasecoder_llm_20261202"))
import pllm_common as C
import pllm_render as render


def evaluate(encoder, scene, original, scale):
    scene = deepcopy(scene)
    center = np.asarray(scene["array_center"])
    src = deepcopy(original)
    src["pos"] = (center + scale*(np.asarray(src["pos"])-center)).tolist()
    src["dist"] *= scale
    src["start"] = 0
    scene.update(sources=[src], n_samples=src["n"])
    info, normalized = render.render(json.dumps(scene))
    gain, = info["gains"]
    assert gain > 0 and np.isclose(np.linalg.norm(np.asarray(src["pos"])-center),src["dist"])
    emb = encoder.mic_emb(scene["mics_rel"])
    windows = render.windows(normalized)
    starts = np.arange(len(windows))*C.HOP
    full = np.flatnonzero(starts+C.WIN<=len(normalized))
    # Same complete frames of this utterance in all four counterfactuals.
    ix = full[np.linspace(0,len(full)-1,min(12,len(full)),dtype=int)]
    modes = {}
    for name, divisor in (("dry_rms_matched",1.), ("physical_rir",gain)):
        wave = (windows[ix]/divisor).astype("f4")
        features = encoder.ut.get_mag_phase_features(encoder.jnp.asarray(wave),hparams=encoder.hp)
        az, di, el, _ = encoder.cu.eval_step(encoder.model,features,emb)
        probs = np.asarray(di)
        az = np.asarray(az)
        forced = probs[:,:12].argmax(1)
        modes[name] = dict(dry_frame_indices=ix.tolist(),az_emissions=int((az.argmax(1)!=37).sum()),
            distance_emissions=int((probs.argmax(1)!=12).sum()),distance_classes=probs.argmax(1).tolist(),
            forced_median_m=float(np.median(np.asarray(C.DIST_GRID_M)[forced])),
            rms=float(np.sqrt(np.mean(wave.astype("f8")**2))))
    return dict(distance_m=src["dist"], normalization_gain=gain,modes=modes)


def main():
    import pyroomacoustics as pra
    pra.constants.set("num_threads",1)
    encoder = render.Encoder()
    folder = here/"gemma-distance-gain"
    folder.mkdir(exist_ok=True)
    result = {}
    speaker_sets = {}
    for split in ("train","val"):
        scenes = [json.loads(line) for line in (C.OUT/f"data/specs-{split}.jsonl").read_text().splitlines()]
        candidates = [s for s in scenes if any(not v["dropped"] and v["dist"]>=.6 and v["n"]>=C.WIN for v in s["sources"])]
        chosen = sorted(candidates,key=lambda s:hashlib.sha256(s["id"].encode()).digest())[:16]
        rows = []
        speaker_sets[split] = set()
        for scene in chosen:
            original = next(v for v in scene["sources"] if not v["dropped"] and v["dist"]>=.6 and v["n"]>=C.WIN)
            speaker_sets[split].add(original["spk"])
            path = folder/(scene["id"]+".json")
            if not path.exists():
                row = dict(scene=scene["id"], speaker=original["spk"], utterance=original["utt"],
                    near=evaluate(encoder,scene,original,.5),far=evaluate(encoder,scene,original,1.))
                temp = path.with_suffix(".pending")
                temp.write_text(json.dumps(row,indent=1)+"\n")
                temp.replace(path)
            rows.append(json.loads(path.read_bytes()))
        result[split] = {}
        for mode in ("dry_rms_matched","physical_rir"):
            near = [r["near"]["modes"][mode] for r in rows]
            far = [r["far"]["modes"][mode] for r in rows]
            delta = [f["forced_median_m"]-n["forced_median_m"] for n,f in zip(near,far,strict=True)]
            result[split][mode] = dict(pairs=len(delta),correct_order=sum(d>0 for d in delta),
                tied=sum(d==0 for d in delta),reversed=sum(d<0 for d in delta),
                frames=sum(len(x["distance_classes"]) for x in near+far),
                az_emissions=sum(x["az_emissions"] for x in near+far),
                distance_emissions=sum(x["distance_emissions"] for x in near+far),
                distance_mae_m=float(np.mean([abs(r[p]["distance_m"]-r[p]["modes"][mode]["forced_median_m"])
                                              for r in rows for p in ("near","far")])))
    assert speaker_sets["train"].isdisjoint(speaker_sets["val"])
    (folder/"summary.json").write_text(json.dumps(result,indent=1)+"\n")


if __name__=="__main__":
    main()
