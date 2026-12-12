"""Verify the deployable SPATEX spectrum patch against paired projected evaluation outputs."""
import argparse
import ctypes
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from unittest.mock import patch

import torch

here=Path(__file__).resolve().parent
root=here.parents[1]
sys.path.insert(0,str(here.parent/"followup-20261205"))
import batch_eight as release
from pact import inference


def digest(value):
    return hashlib.sha256(value).hexdigest()


def run(device):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if device=="cuda":
        release.set_tf32(torch)
        torch.cuda.set_per_process_memory_fraction(.75)
    upstream=root/".artifacts/src/spatex"
    source="src/training/network_TACDeFTAN2.py"
    upstream_bytes=subprocess.check_output(["git","-C",upstream,"show","9d0cd2d:"+source])
    assert (upstream/source).read_bytes()==upstream_bytes
    diff=root/"patches/spatex-hermitian-inverse.patch"
    receipt=dict(device=device, revision="9d0cd2d5eaffb0af20aa1a3e458a56afe2411f05",
        torch=str(torch.__version__),patch_sha256=digest(diff.read_bytes()), rows=[])
    with tempfile.TemporaryDirectory() as tmp:
        local=Path(tmp)/source
        local.parent.mkdir(parents=True)
        local.write_bytes(upstream_bytes)
        subprocess.run(["patch","--batch","-s","-p1","-i",diff],cwd=tmp,check=True)
        receipt["source_sha256"]=digest(local.read_bytes())
        spec=importlib.util.spec_from_file_location("spatex_corrected_inverse",local)
        module=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        for subset,start in (("1_4ch_fixed",0),("10ch_unmatch",0)):
            n=10 if subset.startswith("10") else 8
            cfg=release.score.TREE/"experiments"/("spatex_variable"+("_budget10" if n==10 else ""))/"config.json"
            options=release.read(cfg)["test_data"]
            ds=release.SavedTSETestset(str(release.score.get_subset_path(subset)),max_n_mics=n,
                    **{k:options[k] for k in ("alpha","d_model","azim_type")})
            with patch.object(inference,"Net",module.Net):
                model=inference.load_model(str(cfg),str(release.score.TREE/"checkpoints/spatex_variable.pt"),device).eval()
            previous=json.loads((here/"spatex-inverse/cuda-fp32"/f"{subset}-{start:03d}.json").read_bytes())["scenes"]
            count=8 if device=="cuda" else 1
            mix,_,en,cue,mask,xyz,meta=release.unpack_batch(release.array_agnostic_collate_fn([ds[i] for i in range(start,start+count)]),device)
            native=torch.istft
            diagnostics={}
            def checked(z,**options):
                assert torch.count_nonzero(z.imag[:,0])==0 and torch.count_nonzero(z.imag[:,-1])==0
                diagnostics.update(window=options["n_fft"],hop=options["hop_length"],one_sided_bins=z.shape[1],
                                   normalized=options.get("normalized",False),spectrum_dtype=str(z.dtype))
                return native(z,**options)
            with torch.inference_mode(),patch.object(torch,"istft",checked):
                y=model(mix,None,en,cue,mic_mask=mask,mic_xyz=xyz)
            assert diagnostics and torch.isfinite(y).all()
            hashes=[digest(y[i,mask[i].bool()].float().cpu().numpy().tobytes()) for i in range(count)]
            if device=="cuda":
                assert hashes==[r["batched"]["projected"]["waveform_sha256"] for r in previous]
            receipt["rows"].append(dict(subset=subset, scenes=count, inverse=diagnostics, output_sha256=hashes))
    if device=="cuda":
        lines=Path("/proc/self/maps").read_text().splitlines()
        libs={line.split()[-1] for line in lines if "/libcufft.so" in line}
        lib,=libs
        version=ctypes.c_int()
        assert ctypes.CDLL(lib).cufftGetVersion(ctypes.byref(version))==0
        receipt["cuda"]=torch.version.cuda
        receipt["cufft"]=dict(path=lib,version=version.value)
    output=here/f"spatex-inverse-patch-{device}.json"
    output.write_text(json.dumps(receipt,indent=1)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("device",choices=("cpu","cuda"))
    run(parser.parse_args().device)
