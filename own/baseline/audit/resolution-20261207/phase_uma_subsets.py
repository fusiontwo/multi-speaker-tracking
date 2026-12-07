"""Compare the UMA16 selector to direct PCM channel indexing on a real recording."""
from pathlib import Path
import hashlib
import json
import subprocess
from tempfile import TemporaryDirectory

import soundfile as sf

here = Path(__file__).resolve().parent
root = here.parents[1]


def compare():
    source = root/".artifacts/outputs/uma16-inference-20261203/attempt-qtqd2_52/uma16-2s.wav"
    geometry = json.loads((root/"research_baseline/inference/uma16_spread8.json").read_bytes())
    values, rate = sf.read(source, dtype="int32")
    assert values.shape == (32000,16) and rate == 16000
    base = ["python3","-Bm","research_baseline.inference","phasecoder"]
    report = {"source":str(source),"sha256":hashlib.sha256(source.read_bytes()).hexdigest(),"subsets":[]}
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        for n in (3,5,8):
            order = [7,0,4,1,3,2,6,5][:n]
            chan = [geometry["uma16_channels"][i] for i in order]
            spec = {"uma16_channels":chan,"mic_xyz":[geometry["mic_xyz"][i] for i in order]}
            geometry_path = folder/f"g{n}.json"
            geometry_path.write_text(json.dumps(spec))
            subset = folder/f"subset{n}.wav"
            sf.write(subset, values[:,chan], rate, subtype="PCM_32")
            direct, selected = [folder/f"{label}{n}.csv" for label in ("direct","selected")]
            common = ["--geometry",str(geometry_path),"--gain","raw"]
            subprocess.run([*base,str(subset),str(direct),*common],cwd=root,check=True)
            subprocess.run([*base,str(source),str(selected),*common,"--uma16-channels",*map(str,chan)],cwd=root,check=True)
            data = direct.read_bytes()
            assert data == selected.read_bytes() and len(data.splitlines()) == 9
            report["subsets"].append(dict(channels=chan,frames=8,csv_sha256=hashlib.sha256(data).hexdigest()))
        for count in (2,9):
            result = subprocess.run([*base,str(source),str(folder/"invalid.csv"),*common,"--uma16-channels",
                                     *map(str,range(count))],cwd=root,capture_output=True,text=True)
            assert result.returncode and "3–8 selected UMA16 channels" in result.stderr
    return report


if __name__ == "__main__":
    (here/"phase-uma-subsets.json").write_text(json.dumps(compare(),indent=1)+"\n")
