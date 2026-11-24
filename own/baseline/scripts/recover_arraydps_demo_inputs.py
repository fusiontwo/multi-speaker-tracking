"""Re-synthesize the five published ArrayDPS examples from their released anechoic speech."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import re

import numpy as np
import requests
import soundfile as sf
from sms_wsj.database.create_rirs import get_rng, scenarios
from sms_wsj.database.utils import scenario_map_fn
from sms_wsj.reverb.reverb_utils import generate_rir

from common.file_hash import sha256_file
from evaluation.metrics import si_sdr

ROOT = "https://arraydps.github.io/ArrayDPSDemo/"
SPLIT = "test_eval92"


def fetch(relative, root):
    target = root / relative
    remote = requests.get(ROOT + relative, timeout=60)
    remote.raise_for_status()
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_file() and target.read_bytes() != remote.content:
        raise ValueError(f"Local public demo differs from remote {relative}")
    if not target.is_file():
        target.write_bytes(remote.content)
    return target


def synthesize(task):
    key, room, base, folder = task
    files = [fetch(f"demo_results/anechoic/smswsj/{key}/s{i}.wav", base) for i in (1, 2)]
    speech = []
    for f in files:
        signal, sr = sf.read(f)
        if sr != 8000 or signal.ndim != 1:
            raise ValueError(f"Unexpected anechoic source format in {f}")
        speech.append(signal)
    if len(speech[0]) != len(speech[1]):
        raise ValueError("Expected author-padded synchronous source files")
    samples = len(speech[0])
    h = generate_rir(room_dimensions=room["room_dimensions"], source_positions=np.array(room["source_position"])[:, :2],
                     sensor_positions=room["sensor_position"], sound_decay_time=room["sound_decay_time"],
                     sample_rate=8000, filter_length=8192, sound_velocity=343)
    # The publisher's two anechoic waveforms already include the dataset offsets.
    # The ID-seeded random gains are the first draw of get_randomized_example.
    gains = get_rng(SPLIT, key).uniform(0, 5, size=2)
    example = dict(example_id=key, num_speakers=2, offset=[0, 0], log_weights=gains - gains.mean(),
                   num_samples=dict(original_source=[samples, samples], observation=samples),
                   audio_data=dict(original_source=speech, rir=h))
    result = scenario_map_fn(example)["audio_data"]
    waves = dict(observation=result["observation"])
    for i in range(2):
        waves[f"early_{i}"] = result["speech_reverberation_early"][i]
        waves[f"tail_{i}"] = result["speech_reverberation_tail"][i]
    written = {}
    for name, wave in waves.items():
        tag, _, speaker = name.partition("_")
        filename = key + ("_" + speaker if speaker else "") + ".wav"
        path = folder / tag / SPLIT / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(path, wave.T, 8000, subtype="FLOAT")
        written[name] = dict(path=str(path), sha256=sha256_file(path))
    # Only now compare against the independently published channel zero. No fitted gains,
    # delay, source permutation or alignment enter simulation.
    comparisons = {}
    demo = {"mixture": f"demo_results/mixture/smswsj/{key}.wav",
            **{f"image_{i}": f"demo_results/clean/smswsj/{key}/s{i+1}.wav" for i in range(2)}}
    candidates = {"mixture": waves["observation"][0],
                  **{f"image_{i}": (waves[f"early_{i}"] + waves[f"tail_{i}"])[0] for i in range(2)}}
    for label, rel in demo.items():
        p = fetch(rel, base)
        gold, sr = sf.read(p)
        if sr != 8000 or gold.shape != (samples,):
            raise ValueError(f"Invalid held-out channel verification file {p}")
        comparisons[label] = dict(released_sha256=sha256_file(p), si_sdr_db=si_sdr(gold, candidates[label]))
    print(key, comparisons, flush=True)
    return dict(id=key, sample_rate=8000, samples=samples, sources={str(p): sha256_file(p) for p in files},
                weights_db=example["log_weights"].tolist(), generated=written, channel0_checks=comparisons)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("receipt", type=Path)
    p.add_argument("--downloads", type=Path, default=Path("data_external/arraydps_author_examples"))
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    index = fetch("index.html", args.downloads)
    ids = sorted(set(re.findall(r'src="demo_results/anechoic/smswsj/(\d+_\w+_\w+)/s[12]\.wav"', index.read_text())))
    if len(ids) != 5:
        raise ValueError("Unexpected author demo roster")
    geometry = args.output / "geometry"
    if not (geometry / "scenarios.json").exists():
        scenarios(str(geometry), {SPLIT: {"count": 1332}}, dict(number_of_sources=4, number_of_sensors=6,
              sensor_shape="circular", center=[[4.], [3.], [1.5]], scale=.1, room=[[8], [6], [3]],
              random_box=[[.4], [.4], [.4]]), dict(low=.2, high=.5), False)
    rooms = json.loads((geometry / "scenarios.json").read_text())["datasets"][SPLIT]
    with ProcessPoolExecutor(args.workers) as pool:
        results = list(pool.map(synthesize, [(k, rooms[k.split("_")[0]], args.downloads, args.output) for k in ids]))
    with (args.output / "manifest.jsonl").open("w") as f:
        for r in results:
            recording = dict(recording="array", audio_paths=[r["generated"]["observation"]["path"]])
            print(json.dumps(dict(dataset="arraydps-demo", split="released_examples", session=r["id"], recordings=[recording])), file=f)
    args.receipt.parent.mkdir(parents=True, exist_ok=True)
    args.receipt.write_text(json.dumps(dict(examples=results, source=ROOT, manifest_sha256=sha256_file(args.output/"manifest.jsonl"),
        geometry_sha256=sha256_file(geometry/"scenarios.json"), code_sha256=sha256_file(__file__),
        scope="Five author-selected PCM demo pairs with published timing. Three measured-versus-regenerated channel-zero checks per mixture. No original channels 2/4 published for direct verification."), indent=2)+"\n")


if __name__ == "__main__":
    main()
