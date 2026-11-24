"""Independently render restored demo channels with the archived six-channel SMS-WSJ responses."""
import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf
from sms_wsj.database.create_rirs import get_rng
from sms_wsj.database.utils import scenario_map_fn

from common.file_hash import sha256_file

SPLIT = "test_eval92"


def run(render, archive, output):
    report = {}
    for row in json.loads(render.read_text())["examples"]:
        sid = row["id"]
        room = sid.split("_")[0]
        rirs = [archive / SPLIT / room / f"h_{i}.wav" for i in range(2)]
        archived = []
        for path in rirs:
            h, sr = sf.read(path, always_2d=True)
            if sr != 8000 or h.shape != (8192, 6):
                raise ValueError(f"Invalid archived RIR {path}")
            archived.append(h.T)
        speech = []
        for path, expected in sorted(row["sources"].items()):
            if sha256_file(path) != expected:
                raise ValueError(f"Anechoic source changed for {sid}")
            signal, sr = sf.read(path)
            if sr != 8000 or len(signal) != row["samples"]:
                raise ValueError(f"Wrong source for {sid}")
            speech.append(signal)
        n = row["samples"]
        gains = get_rng(SPLIT, sid).uniform(0, 5, size=2)
        example = dict(example_id=sid, num_speakers=2, offset=[0, 0], log_weights=gains-gains.mean(),
                       num_samples=dict(original_source=[n,n], observation=n),
                       audio_data=dict(original_source=speech, rir=np.stack(archived)))
        result = scenario_map_fn(example)["audio_data"]
        arrays = {"observation":result["observation"]}
        for name in ["early","tail"]:
            arrays.update({f"{name}_{i}":result["speech_reverberation_"+name][i] for i in range(2)})
        comparisons = {}
        for name, samples in arrays.items():
            item = row["generated"][name]
            if sha256_file(item["path"]) != item["sha256"]:
                raise ValueError("Previously synthesized test waveform changed")
            saved, sr = sf.read(item["path"], dtype="float32", always_2d=True)
            new = samples.T.astype(np.float32)
            if sr != 8000 or new.shape != (n,6) or saved.shape != new.shape:
                raise ValueError("Unexpected array comparison")
            comparisons[name] = dict(samples=n, channels=6, differing_samples_per_channel=np.count_nonzero(new!=saved,axis=0).tolist(),
                                     max_abs_per_channel=np.max(np.abs(new-saved),axis=0).tolist())
        report[sid] = dict(archived_rir_sha256={str(p):sha256_file(p) for p in rirs}, comparison=comparisons)
    output.write_text(json.dumps(dict(source="https://zenodo.org/records/3517889", render_sha256=sha256_file(render),
                     comparisons=report, scope="Author demo sources rendered independently with original and regenerated RIRs."), indent=2)+"\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("render",type=Path)
    p.add_argument("archive",type=Path)
    p.add_argument("output",type=Path)
    a = p.parse_args()
    run(a.render, a.archive, a.output)
