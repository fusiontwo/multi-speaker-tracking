"""Compare native isolated BF16 dispatch with the exact retained two-stack tensors."""
import hashlib
import json
from pathlib import Path
import sys
import tarfile
import tempfile
import shutil
import subprocess

import numpy as np
import torch
import torch.nn.functional as F

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
TRACE=HERE.parent/"final-20261206/nemo"


def sha(t):
    return hashlib.sha256(t.cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def main(side):
    torch.set_num_threads(1)
    trace=json.loads((TRACE/side/"trace.json").read_bytes())
    cfg=trace["runtime"]
    assert torch.__version__==trace["torch"] and torch.version.cuda==cfg["cuda"]
    torch.set_float32_matmul_precision(cfg["matmul_precision"])
    torch.backends.cuda.matmul.allow_tf32=cfg["matmul_tf32"]
    torch.backends.cudnn.allow_tf32=cfg["cudnn_tf32"]
    archive=ROOT/".artifacts/models/nemotron/Nemotron-3-Diarization.nemo"
    with tarfile.open(archive) as tar, tar.extractfile("model_weights.ckpt") as f, tempfile.TemporaryFile(dir="/dev/shm") as weights:
        shutil.copyfileobj(f,weights)
        weights.seek(0)
        state=torch.load(weights,map_location="cpu",weights_only=True)
    w,b=[state["encoder.layers.0.ffn.net.3."+k].to("cuda",torch.bfloat16) for k in ("weight","bias")]
    del state
    out={}
    for name,folder in [("gelu",TRACE/side/"numeric"),("linear",TRACE/"linear"/side)]:
        t=json.loads((folder/"trace.json").read_bytes())
        layout=t["operation"]["input_layouts"][0]
        x=torch.from_numpy(np.load(folder/"inputs.npy")).to("cuda",torch.bfloat16)
        bound=t["target"]["leaves"]
        assert list(x.stride())==layout["stride"] and sha(x)==bound["inputs"]["bound"]["sha256"]
        if name=="linear":
            assert [sha(p) for p in (w,b)]==[t["operation"]["directly_owned_tensors"][k]["sha256"] for k in ("weight","bias")]
        expected=torch.from_numpy(np.load(folder/"output.npy")).to("cuda",torch.bfloat16)
        assert sha(expected)==bound["output"]["bound"]["sha256"]
        def native():
            return F.gelu(x,approximate="none") if name=="gelu" else F.linear(x,w,b)
        with torch.no_grad(), torch.autocast("cuda",dtype=torch.bfloat16):
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]) as profile:
                y=native()
                torch.cuda.synchronize()
            records={}
            def record(key,value):
                records[key]=dict(sha256=sha(value),different=int((value!=expected).sum()),
                                  max_abs=float((value.float()-expected.float()).abs().max()))
            record("native",y)
            if name=="linear":
                default=torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
                try:
                    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
                    record("full_accumulator",native())
                finally:
                    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=default
                record("separate_bias",F.linear(x,w)+b)
            else:
                record("fp32_then_bf16",F.gelu(x.float(),approximate="none").bfloat16())
                record("tanh",F.gelu(x,approximate="tanh"))
            out[name]=dict(shape=list(x.shape),stride=list(x.stride()),measurements=records,
                           events=sorted({(str(e.device_type),e.name) for e in profile.events()}))
    libs={p.split()[-1] for p in Path("/proc/self/maps").read_text().splitlines() if "/" in p and any(lib in p for lib in ("libcublas","libcudnn","libcudart"))}
    result=dict(side=side,torch=str(torch.__version__),cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),
                runtime=cfg,driver=subprocess.check_output(["nvidia-smi","--query-gpu=driver_version,name,memory.total","--format=csv,noheader"],text=True).strip(),
                libraries=sorted(libs),results=out)
    p=HERE/f"nemo-dispatch-{side}.json"
    p.with_suffix(".pending").write_text(json.dumps(result,indent=2))
    p.with_suffix(".pending").replace(p)


if __name__=="__main__":
    main(sys.argv[1])
