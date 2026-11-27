"""Observe the installed PESQ utterance detector on the two failed three-speaker input controls."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

BASE = Path(__file__).resolve().parents[1]
ROOT = (BASE / ".artifacts").resolve()
CASES = ((2123,3), (2237,1))
MEASURES = ("source_to_mixture","source_to_itself","mixture_to_itself")
PESQ_REV = "12e50a123643960795e4f6ee08b9dbcb53601b51"
RELEASE_SHA256 = {
    "pesqmod.c":"167b5bd0fe25d92516c011ed34ed2508702f54a97d2e5e3e25735f331d04db85",
    "pesq.h":"d5840720f392e57ff81d27c4fcd58fcc5e8e548f8e4ede7c2d0ff662244a64f0",
    "_pesq.py":"436da794dad7d154cf32ac23b83312c14b6f07c1d0c9ade4b72f4966bfcb4916",
}

# This observer only reads the arguments and return state of the installed scoring binary.
OBSERVER = """
set pagination off
set breakpoint pending on
set debuginfod enabled off
python
import gdb, json
class Returned(gdb.FinishBreakpoint):
    def __init__(self, info, rec):
        super().__init__(internal=True)
        self.info, self.rec = info, rec
    def stop(self):
        self.rec['native_utterances'] = int(self.info['Nutterances'])
        print('PESQ_VAD ' + json.dumps(self.rec), flush=True)
        return False
class Detect(gdb.Breakpoint):
    def stop(self):
        ref = gdb.parse_and_eval('ref_info')
        deg = gdb.parse_and_eval('deg_info')
        info = gdb.parse_and_eval('err_info')
        hop = int(gdb.parse_and_eval('Downsample'))
        n = int(ref['Nsamples']) // hop
        delay = int(info['Crude_DelayEst'])
        runs, start = [], None
        for i in range(n):
            v = float(ref['VAD'][i])
            if start is None and v > 0:
                start = i
            if start is not None and (v == 0 or i == n-1):
                runs.append([start,i])
                start = None
        Returned(info, dict(hop=hop, reference_samples=int(ref['Nsamples']), estimate_samples=int(deg['Nsamples']),
                            delay_samples=delay, positive_reference_vad_runs=runs))
        return False
Detect('id_utterances')
end
run
"""


def sha(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def inputs():
    import soundfile as sf
    from pesq import pesq, NoUtterancesError
    for index,speaker in CASES:
        folder = ROOT / "data/arraydps/merl-3mix-test" / f"{index:04d}"
        manifest = json.loads((folder/"manifest.json").read_bytes())
        waves = []
        for name in (f"s{speaker}","mix"):
            spec = manifest["files"][name]
            path = folder / spec["file"]
            assert sha(path) == spec["sha256"]
            data, rate = sf.read(path,dtype="float64",always_2d=True)
            assert rate == 8000
            waves.append(data[:,0])
        ref,mix = waves
        for kind,(a,b) in zip(MEASURES,((ref,mix),(ref,ref),(mix,mix)),strict=True):
            try:
                value = float(pesq(8000,a,b,"nb"))
            except NoUtterancesError:
                value = None
            print("PESQ_SCORE "+json.dumps([index,speaker,kind,value]),flush=True)


def main():
    import pesq
    package = Path(pesq.__file__).resolve().parent
    library, = package.glob("cypesq*.so")
    for name,digest in RELEASE_SHA256.items():
        assert hashlib.sha256((package/name).read_bytes().replace(b"\r\n",b"\n")).hexdigest() == digest
    header = (package/"pesq.h").read_text()
    minimum, = [int(l.split()[2]) for l in header.splitlines() if l.startswith("#define MINUTTLENGTH ")]
    target = BASE / "evidence/inputs/arraydps-pesq-identity.json"
    previous = {r["index"]:r for r in json.loads(target.read_bytes())["rows"]}
    with tempfile.TemporaryDirectory() as temp:
        cmds = Path(temp)/"observer.gdb"
        cmds.write_text(OBSERVER)
        proc = subprocess.run(["gdb","-nx","-q","-batch","-x",cmds,"--args",sys.executable,
                               str(Path(__file__).resolve()),"--inside"], env=dict(os.environ,OPENBLAS_NUM_THREADS="1",
                               OMP_NUM_THREADS="1",DEBUGINFOD_URLS=""),text=True,capture_output=True,timeout=90)
    if proc.returncode or "exited normally" not in proc.stdout:
        raise RuntimeError((proc.stdout + proc.stderr)[-2200:])
    traces = [json.loads(l.removeprefix("PESQ_VAD ")) for l in proc.stdout.splitlines() if l.startswith("PESQ_VAD ")]
    scores = [json.loads(l.removeprefix("PESQ_SCORE ")) for l in proc.stdout.splitlines() if l.startswith("PESQ_SCORE ")]
    assert len(traces) == len(scores) == len(CASES)*len(MEASURES), (len(traces),len(scores),proc.stderr[-1000:])
    for trace,(index,speaker,kind,value) in zip(traces,scores,strict=True):
        control = previous[index]
        assert control["speaker"] == speaker and value == control[kind]["value"]
        hop,delay=trace["hop"],trace["delay_samples"]
        begin = minimum-int(delay/hop)
        end = int((trace["estimate_samples"]-delay)/hop)-minimum
        intervals = trace["positive_reference_vad_runs"]
        rejected = [{"start":a,"stop":b,"too_short":b-a<minimum,"outside_degraded_end":a>=end,
                     "outside_degraded_start":b<=begin} for a,b in intervals]
        count = sum(not (r["too_short"] or r["outside_degraded_end"] or r["outside_degraded_start"]) for r in rejected)
        assert count == trace["native_utterances"] and (count == 0) == (value is None)
        trace.update(index=index,speaker=speaker,kind=kind,value=value,length_floor_frames=minimum,
                     admissible_overlap_boundaries=[begin,end],candidate_tests=rejected)
    result = dict(binary_sha256=sha(library),module_sha256={p:sha(package/p) for p in RELEASE_SHA256},
                  executable=sys.executable, upstream_commit=PESQ_REV,
                  upstream_url=f"https://github.com/ludlows/PESQ/tree/{PESQ_REV}/pesq",upstream_sha256=RELEASE_SHA256,
                  observer_sha256=hashlib.sha256(OBSERVER.encode()).hexdigest(),control_sha256=sha(target),traces=traces,
                  scope="Two mixture-control failures and four self comparisons. Original 8 kHz samples and PESQ binary. No substitution for undefined Table 7 PESQ.")
    environment = Path(sys.executable).parent.parent.name
    assert environment in ("arraydps-gpu","arraydps-independent")
    suffix = "-independent" if environment == "arraydps-independent" else ""
    dest = BASE/"evidence/inputs"/("arraydps-pesq-vad-trace"+suffix+".json")
    dest.write_text(json.dumps(result,indent=2)+"\n")
    for r in traces:
        print(r["index"],r["kind"],r["delay_samples"],r["positive_reference_vad_runs"],r["native_utterances"])


if __name__ == "__main__":
    if sys.argv[1:] == ["--inside"]:
        inputs()
    else:
        main()
