"""Evaluate a small, fully identified first divergent stock operator on its native input."""
import hashlib

def measure(module,args,kwargs,native,torch,*,inputs_unchanged=True):
    import torch.nn.functional as F
    def descriptor(value):
        return dict(shape=list(value.shape),dtype=str(value.dtype),stride=list(value.stride()),
                    storage_offset=value.storage_offset(),device=str(value.device))
    def hash_bytes(t):
        v=t.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy()
        return hashlib.sha256(memoryview(v)).hexdigest()
    state={k:dict(descriptor(v),sha256=hash_bytes(v)) for k,v in
           [*module.named_parameters(recurse=False),*module.named_buffers(recurse=False)]}
    report=dict(module=module.__class__.__module__+'.'+module.__class__.__qualname__,
                directly_owned_tensors=state,training=module.training,autocast=torch.is_autocast_enabled(),
                input_layouts=[descriptor(v) for v in args if torch.is_tensor(v)])
    if not inputs_unchanged:
        return dict(report,eligible=False,reason='input changed between entry and return')
    if type(module) is torch.nn.GELU:
        report['approximate']=module.approximate
    operations=(torch.nn.Linear,torch.nn.Conv1d,torch.nn.Conv2d,torch.nn.LayerNorm,torch.nn.GELU,torch.nn.ReLU)
    if type(module) not in operations:
        return dict(report,eligible=False,reason='module is outside the preregistered stock operators')
    if len(args)!=1 or kwargs or not torch.is_tensor(args[0]) or not torch.is_tensor(native):
        return dict(report,eligible=False,reason='non-unary input signature or non-tensor output')
    x=args[0]
    if not x.is_floating_point() or not native.is_floating_point() or max(x.numel(),native.numel())>1_000_000 or sum(p.numel() for p in module.parameters())>4_000_000:
        return dict(report,eligible=False,reason='dtype or element budget')
    if type(module) in (torch.nn.Conv1d,torch.nn.Conv2d) and module.padding_mode!='zeros':
        return dict(report,eligible=False,reason='nonzero padding mode')
    if not x.is_cuda:
        return dict(report,eligible=False,reason='native CUDA input required')
    with torch.inference_mode():
        reference=native.detach().cpu().double()
        def calc(device,dtype):
            v=x.to(device=device,dtype=dtype)
            def cast(param):return param.to(device=device,dtype=dtype) if param is not None else None
            if type(module)==torch.nn.Linear:return F.linear(v,cast(module.weight),cast(module.bias))
            if type(module) in (torch.nn.Conv1d,torch.nn.Conv2d):
                op=F.conv1d if type(module)==torch.nn.Conv1d else F.conv2d
                return op(v,cast(module.weight),cast(module.bias),module.stride,module.padding,module.dilation,module.groups)
            if type(module)==torch.nn.LayerNorm:return F.layer_norm(v,module.normalized_shape,cast(module.weight),cast(module.bias),module.eps)
            if type(module)==torch.nn.GELU:return F.gelu(v,approximate=module.approximate)
            return F.relu(v)
        def comparison(v):
            t=v.detach().cpu().double()
            assert t.shape==reference.shape and torch.isfinite(t).all() and torch.isfinite(reference).all()
            diff=(t-reference).abs()
            return dict(output_sha256=hash_bytes(v),layout=descriptor(v),native_abs_max=float(diff.max()),
                        native_l2_relative=float(torch.linalg.vector_norm(diff)/torch.linalg.vector_norm(reference).clamp_min(1e-30)))
        cpu=comparison(calc('cpu',torch.float64))
        mm=torch.backends.cuda.matmul.allow_tf32
        conv=torch.backends.cudnn.allow_tf32
        try:
            torch.backends.cuda.matmul.allow_tf32=False
            torch.backends.cudnn.allow_tf32=False
            with torch.autocast('cuda',enabled=False):
                cuda=comparison(calc(x.device,torch.float32))
        finally:
            torch.backends.cuda.matmul.allow_tf32=mm
            torch.backends.cudnn.allow_tf32=conv
    return dict(report,eligible=True,cpu64=cpu,cuda32_tf32_disabled=cuda,native_matmul_tf32=mm,native_cudnn_tf32=conv)
