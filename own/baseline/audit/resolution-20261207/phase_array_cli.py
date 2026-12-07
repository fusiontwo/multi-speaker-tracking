"""Replay measured LOCATA array subsets through the CLI and the pristine 6M evaluation function."""
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import soundfile as sf

here = Path(__file__).resolve().parent
root = here.parents[1]
sys.path.insert(0,str(root/"recipes"))
import phasecoder_research_20261130 as phase


def verify():
    source = root/".artifacts/outputs/locata-research-cli-20261207/8-16000/locata-task2-dev1.wav"
    manifest = json.loads((here/"locata-cli-input.json").read_bytes())
    assert hashlib.sha256(source.read_bytes()).hexdigest() == manifest["inputs"][str(source.resolve())]["sha256"]
    coords = np.asarray(manifest["local_xyz_m"])
    samples, rate = sf.read(source,dtype="float32")
    assert rate == 16000 and samples.shape[1] == 8
    frame_count = len(samples)//phase.FRAME
    model = phase.pv.Model()
    results = []
    with TemporaryDirectory() as temp:
        d = Path(temp)
        for n in range(3,9):
            wav = d/f"array-{n}.wav"
            geom = d/f"geometry-{n}.json"
            target = d/f"azimuth-{n}.csv"
            # Nonconsecutive physical channels in a fixed, non-sorted order.
            order = [6,1,4,0,7,2,5,3][:n] if n < 8 else list(range(8))
            sf.write(wav,samples[:,order],rate,subtype="FLOAT")
            xyz = coords[order]
            geom.write_text(json.dumps(dict(mic_xyz=xyz.tolist())))
            subprocess.run(["python3","-Bm","research_baseline.inference","phasecoder",str(wav),str(target),
                            "--geometry",str(geom),"--gain","raw"],cwd=root,check=True)
            emb = model.embeddings(xyz)
            with target.open() as stream:
                rows = list(csv.DictReader(stream))
            assert len(rows) == frame_count
            expected = []
            for i,row in enumerate(rows):
                original = samples[i*phase.FRAME:(i+1)*phase.FRAME,order]
                feature = model.features(original[None])
                prob = np.asarray(model.checkpoint_utils.eval_step(model.model, feature, emb)[0])
                label = int(prob.argmax())
                expected.append(label)
                assert float(row["start_s"])==i*.25 and float(row["end_s"])==(i+1)*.25
                assert int(row["class"])==label and (row["azimuth_deg"]=="")==(label==phase.NO_SOURCE)
                if label!=phase.NO_SOURCE:
                    assert float(row["azimuth_deg"])==phase.pv.GRIDS["signed"](label)
            sha = hashlib.sha256(target.read_bytes()).hexdigest()
            if n == 8:
                assert sha == json.loads((here/"locata-cli/phasecoder.json").read_bytes())["output_sha256"]
            results.append(dict(hardware_channels_zero_based=order,frames=frame_count,
                emitted=sum(x!=phase.NO_SOURCE for x in expected),reference_classes=expected,csv_sha256=sha))
    return dict(source=str(source),real_seconds=len(samples)/rate,results=results)


if __name__=="__main__":
    (here/"phase-array-cli.json").write_text(json.dumps(verify(),indent=1)+"\n")
