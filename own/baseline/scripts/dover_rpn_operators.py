"""Bind RPNSD's 2018 Faster R-CNN float32 ROIAlign CPU kernels to current PyTorch."""
import ctypes
import importlib.util
from pathlib import Path
import subprocess
import sys
import types

import torch
from torch import nn
from torchvision.ops import nms

from common.file_hash import sha256_file


def load_kernels(repo, work):
    src = repo/"lib/model/roi_align/src/roi_align.c"
    text = src.read_text()
    start = text.index("void ROIAlignForwardCpu", text.index("int roi_align_backward"))
    # Compile the two original pointer-based kernels. Only the obsolete TH tensor API is omitted.
    kernels = text[start:]
    if "THFloatTensor" in kernels or kernels.count("void ROIAlign") != 2:
        raise ValueError("Unknown native Faster R-CNN ROIAlign source")
    work.mkdir(exist_ok=True,parents=True)
    output = work/("roi_align_"+sha256_file(src)[:16]+".so")
    if not output.exists():
        c = work/"roi_align.c"
        c.write_text("#include <math.h>\n"+kernels)
        tmp=output.with_suffix(".tmp.so")
        subprocess.run(["cc","-O2","-shared","-fPIC",str(c),"-o",str(tmp),"-lm"],check=True)
        tmp.replace(output)
    lib = ctypes.CDLL(str(output.resolve()))
    for fn in (lib.ROIAlignForwardCpu, lib.ROIAlignBackwardCpu):
        fn.argtypes = [ctypes.c_void_p,ctypes.c_float,*([ctypes.c_int]*6),ctypes.c_void_p,ctypes.c_void_p]
        fn.restype = None
    return lib


def install(repo, work):
    lib = load_kernels(repo, work)
    source = repo / "lib/model/nms/nms_cpu.py"
    spec = importlib.util.spec_from_file_location("rpnsd_original_cpu_nms", source)
    native_nms = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(native_nms)

    class NativeAlign(torch.autograd.Function):
        @staticmethod
        def forward(ctx, features, rois, h, w, scale):
            batch, channels, height, width = features.shape
            if features.dtype != torch.float32 or min(height,width) < 2 or rois.ndim != 2 or rois.shape[1] != 5:
                raise ValueError("Unsupported native ROIAlign geometry")
            r=rois.detach().to(device="cpu",dtype=torch.float32).contiguous()
            if not torch.isfinite(r).all() or torch.any(r[:,0]<0) or torch.any(r[:,0]>=batch):
                raise ValueError("Invalid ROI batch index or coordinates")
            features_cpu=features.detach().cpu().contiguous()
            result=torch.empty((len(r),channels,h,w),dtype=torch.float32)
            params=(scale,len(r),height,width,channels,h,w)
            lib.ROIAlignForwardCpu(features_cpu.data_ptr(),*params,r.data_ptr(),result.data_ptr())
            ctx.save_for_backward(r)
            ctx.params=params
            ctx.shape=features.shape
            return result.to(features.device)

        @staticmethod
        def backward(ctx, upstream):
            r,=ctx.saved_tensors
            grad=upstream.detach().cpu().contiguous()
            result=torch.zeros(ctx.shape,dtype=torch.float32)
            lib.ROIAlignBackwardCpu(grad.data_ptr(),*ctx.params,r.data_ptr(),result.data_ptr())
            return result.to(upstream.device),None,None,None,None

    class RoIAlignAvg(nn.Module):
        def __init__(self,height,width,scale):
            super().__init__()
            self.height,self.width,self.scale=height,width,scale

        def forward(self,features,rois):
            grid=NativeAlign.apply(features,rois,self.height+1,self.width+1,self.scale)
            return torch.nn.functional.avg_pool2d(grid,2,1)

    class Unused(nn.Module):
        def __init__(self,*args):
            super().__init__()

        def forward(self,*args):
            raise RuntimeError("The registered RPNSD recipe uses the align mode")

    def inclusive_nms(dets, threshold, force_cpu=False):
        if force_cpu:
            return native_nms.nms_cpu(dets.detach().cpu(), threshold).to(device=dets.device,dtype=torch.long)
        boxes = dets[:,:4].clone()
        boxes[:,2:] += 1  # the 2018 kernel's inclusive width and height
        return nms(boxes,dets[:,4],threshold)

    def expose(path, symbol, value):
        module=types.ModuleType(path)
        setattr(module,symbol,value)
        sys.modules[path]=module

    expose("model.roi_align.modules.roi_align","RoIAlignAvg",RoIAlignAvg)
    expose("model.roi_pooling.modules.roi_pool","_RoIPooling",Unused)
    expose("model.roi_crop.modules.roi_crop","_RoICrop",Unused)
    expose("model.roi_crop.functions.roi_crop","RoICropFunction",Unused)
    expose("model.nms.nms_wrapper","nms",inclusive_nms)
    return RoIAlignAvg, inclusive_nms
