"""Observe each naturally propagated state through the first native speaker-cache update."""
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


def install_kernels(model, enabled, stable_head):
    def projection(module):
        native = module.forward
        def apply(x):
            if not enabled():
                return native(x)
            dtype = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else x.dtype
            with torch.autocast("cuda",enabled=False):
                w = module.weight.to(dtype).double()
                b = module.bias.to(dtype).double() if module.bias is not None else None
                return F.linear(x.to(dtype).double(),w,b).to(dtype)
        return apply

    for module in model.modules():
        if isinstance(module,torch.nn.Linear):
            module.forward = projection(module)

    if stable_head:
        head = model.sortformer_modules.subpixel_upsample
        assert isinstance(head,torch.nn.Conv1d) and head.padding_mode=="zeros"
        native_head=head.forward
        def conv(x):
            if not enabled():
                return native_head(x)
            dtype=torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else x.dtype
            with torch.autocast("cuda",enabled=False):
                w=head.weight.to(dtype).double()
                b=head.bias.to(dtype).double() if head.bias is not None else None
                return F.conv1d(x.to(dtype).double(),w,b,head.stride,head.padding,head.dilation,head.groups).to(dtype)
        head.forward=conv


def install(model, side, folder, leaves, dump, stable_head=False):
    control = folder.parents[1]/"nemo-second/double-all"/side/"posterior.npy"
    expected = np.load(control,allow_pickle=False)
    native_update = model.forward_streaming_step
    rows = []
    active = False
    first_cache = None

    install_kernels(model, lambda: active, stable_head)

    def capture(**inputs):
        nonlocal active,first_cache
        step = len(rows)+1
        active = step>=2
        incoming = leaves(inputs["streaming_state"],torch)
        assert "fifo" in incoming and "spkcache" in incoming
        if step<=2:
            dump(folder/f"incoming-{step}.json",incoming)
        state,prediction = native_update(**inputs)
        if step==1 or (step==2 and not stable_head):
            np.testing.assert_array_equal(prediction.float().cpu().numpy(),expected[:,:step*24])
        length = getattr(state,"spkcache_lengths",None)
        occupied = int(length.max()) if torch.is_tensor(length) else state.spkcache.shape[1]
        if occupied and first_cache is None:
            first_cache = step
        rows.append(dict(step=step, input=leaves(inputs["processed_signal"],torch), occupied=occupied,
            incoming=incoming,state=leaves(state,torch), emitted=leaves(prediction[:,-24:],torch)))
        if first_cache is not None and step==first_cache+1:
            dump(folder/"cache.json",dict(side=side,source=str(control),stable_head=stable_head,first_cache=first_cache,
                                          rows=rows,final_posterior=leaves(prediction,torch)))
            raise SystemExit(0)
        return state,prediction
    model.forward_streaming_step = capture


def compare(folder):
    a,b = [json.loads((folder/s/"cache.json").read_bytes()) for s in "AB"]
    assert a["first_cache"]==b["first_cache"] and len(a["rows"])==len(b["rows"])==a["first_cache"]+1
    results=[]
    for x,y in zip(a["rows"],b["rows"],strict=True):
        assert x["input"]==y["input"] and x["step"]==y["step"] and x["state"].keys()==y["state"].keys()
        results.append(dict(step=x["step"],posterior_equal=x["emitted"]==y["emitted"],
            unequal_state_fields=[k for k in x["state"] if x["state"][k]!=y["state"][k]]))
    fields={k:next((r["step"] for r in results if k in r["unequal_state_fields"]),None) for k in a["rows"][0]["state"]}
    (folder/"comparison.json").write_text(json.dumps(dict(first_cache=a["first_cache"],
        first_state_field_difference=fields,final_posterior_equal=a["final_posterior"]==b["final_posterior"],
        steps_with_equal_emission=sum(r["posterior_equal"] for r in results),rows=results),indent=1)+"\n")


if __name__=="__main__":
    import sys
    compare(Path(__file__).resolve().parent/sys.argv[1])
