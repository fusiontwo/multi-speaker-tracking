"""Compute the released DiCoW CTC forward-state recurrence on CUDA in its original time order."""
import atexit
import hashlib
import json
import os
from pathlib import Path

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _logaddexp(a,b):
    # ATen v2.8.0 LogAddExpKernel.cu uses the FP32 libdevice operations in this order.
    value=tl.maximum(a,b)+libdevice.log1p(libdevice.exp(-tl.abs(a-b)))
    return tl.where((tl.abs(a)==float('inf')) & (a==b),a,value)


@triton.jit
def _forward(states,phi,emission,blank,first,T:tl.constexpr,K:tl.constexpr,BLOCK:tl.constexpr):
    batch=tl.program_id(0)
    label=tl.program_id(1)*BLOCK+tl.arange(0,BLOCK)
    valid=label<K
    start=tl.load(first).to(tl.int32)
    offset=batch*T*K+label
    prev=tl.load(states+batch*T*2*K+(start-1)*2*K+label,mask=valid,other=0.).to(tl.float32)
    prev_blank=tl.load(states+batch*T*2*K+(start-1)*2*K+K+label,mask=valid,other=0.).to(tl.float32)
    for t in range(start,T):
        current=_logaddexp(prev,tl.load(phi+offset+(t-1)*K,mask=valid,other=0.).to(tl.float32))
        current+=tl.load(emission+offset+t*K,mask=valid,other=0.).to(tl.float32)
        current_blank=_logaddexp(prev,prev_blank)+tl.load(blank+batch*T+t).to(tl.float32)
        tl.store(states+batch*T*2*K+t*2*K+label,current,mask=valid)
        tl.store(states+batch*T*2*K+t*2*K+K+label,current_blank,mask=valid)
        prev=current
        prev_blank=current_blank


def forward(states,phi,emission,blank,start):
    b,t,k=phi.shape
    assert states.shape==(b,t,2,k) and emission.shape==(b,t,k) and blank.shape==(b,t)
    assert states.dtype==torch.float32 and phi.dtype==torch.float32 and states.is_contiguous()
    assert all(a.device==states.device for a in (phi,emission,blank,start)) and states.is_cuda
    # Each thread retains both previous FP32 states for one candidate. The official start is shared across beams.
    _forward[(b,triton.cdiv(k,32))](states,phi.contiguous(),emission.contiguous(),blank.contiguous(),
                                     start.min(),t,k,BLOCK=32,num_warps=1,enable_fp_fusion=False)


_calls=0
_checks=[]


def advance(states,phi,emission,blank,start):
    global _calls
    _calls+=1
    check=_calls<=int(os.environ.get('DICOW_CHECK_CTC_STATES','0'))
    result=states.clone() if check else states
    forward(result,phi,emission,blank,start)
    return result if check else None


def verify_original(states,candidate):
    assert torch.equal(states,candidate), 'CUDA CTC state differs from the official recurrence'
    _checks.append(dict(call=_calls,shape=list(states.shape),state_sha256=hashlib.sha256(
        states.detach().cpu().contiguous().numpy().tobytes()).hexdigest()))


@atexit.register
def record():
    if _calls and os.environ.get('EXPERIMENT_PATH'):
        path=Path(os.environ['EXPERIMENT_PATH'])/'ctc-recurrence.json'
        path.write_text(json.dumps(dict(calls=_calls,checks=_checks),indent=2)+'\n')
