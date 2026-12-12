"""Derive the first recorded CUDA GELU transfer function without loading a model or a GPU."""
from collections import OrderedDict
import hashlib
import io
import json
import math
from pathlib import Path
import pickle
import runpy
import struct
import sys
from urllib.request import urlopen
import zipfile

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
ART=ROOT/'.artifacts'
TRACE=ART/'outputs/nemo-first-divergence-nemo-official-cu13-sdm-30.4-EN2002b'
PRIOR=ROOT/'evidence/inputs/nemotron-first-divergence-ops-nemo-official-cu13-sdm-30.4-EN2002b.json'
SHAPE=(1,380,2048)


def sha(data):
    return hashlib.sha256(data).hexdigest()


class Index(pickle.Unpickler):
    def find_class(self,module,name):
        if (module,name)==('torch._utils','_rebuild_tensor_v2'):
            return lambda storage,offset,shape,strides,grad,hooks:(storage,offset,shape,strides)
        if module=='torch' and name in ('BFloat16Storage','FloatStorage','LongStorage'):
            return name
        if (module,name)==('collections','OrderedDict'):
            return OrderedDict
        raise ValueError((module,name))

    def persistent_load(self,pid):
        return pid


def tensor_bits(z,call):
    (store,offset,shape,stride),=call['outputs']
    kind,dtype,key,device,n=store
    assert (kind,dtype,device,offset,shape,stride,n)==('storage','BFloat16Storage','cpu',0,SHAPE,(778240,2048,1),math.prod(SHAPE))
    data=z.read('calls/data/'+key)
    assert len(data)==2*n and sha(('torch.bfloat16'+str(shape)).encode()+data)==call['output_digest']
    assert sys.byteorder=='little'
    return memoryview(data).cast('H')


def trace(side):
    with zipfile.ZipFile(TRACE/side/'calls.pt') as z:
        metadata=z.read('calls/data.pkl')
        calls=Index(io.BytesIO(metadata)).load()
        assert len(calls)==958
        a,b=calls[13:15]
        assert (a['cls'],b['cls'],b['input_digest'])==('Linear','GELU',a['output_digest'])
        return tensor_bits(z,a),tensor_bits(z,b),dict(metadata_sha256=sha(metadata),input_digest=b['input_digest'],
                  output_digest=b['output_digest'],prefix=[v['output_digest'] for v in calls[:14]])


def value(u):
    return struct.unpack('>f',struct.pack('>I',int(u)<<16))[0]


def bf16(x):
    sign=0x8000 if math.copysign(1,x)<0 else 0
    if x==0:
        return sign
    x=abs(x)
    _,e=math.frexp(x)
    if e < -125:
        return sign+round(math.ldexp(x,133))
    m=round(math.ldexp(x,8-e))
    return sign+((e+125)<<7)+m


def float32(x):
    return struct.unpack('<f',struct.pack('<f',x))[0]


def run():
    assert all(bf16(value(q))==q for q in [0,0x8000,1,127,128,0x3f80,0x3f81,0xbf80,0xc010])
    assert [bf16(v) for v in [1+2**-8,1+3*2**-8,-1-2**-8]]==[0x3f80,0x3f82,0xbf80]
    prev=json.loads(PRIOR.read_bytes())
    ax,ay,am=trace('cu13')
    bx,by,bm=trace('cu12')
    assert am['prefix']==bm['prefix'] and ax==bx
    del am['prefix'],bm['prefix']
    freq=[0]*65536
    lut={side:{} for side in ('cu13','cu12')}
    for q,y13,y12 in zip(ax,ay,by,strict=True):
        freq[q]+=1
        assert lut['cu13'].setdefault(q,y13)==y13
        assert lut['cu12'].setdefault(q,y12)==y12
    n_total=len(ax)
    del ax,ay,bx,by
    codes=sorted(lut['cu13'])
    diff=[q for q in codes if lut['cu13'][q]!=lut['cu12'][q]]
    n=sum(freq[q] for q in diff)
    prior=prev['first_differing_operation']
    assert prior['index']==14 and n/n_total==prior['fraction_elements_different']
    assert max(abs(value(lut['cu13'][q])-value(lut['cu12'][q])) for q in diff)==prior['max_abs_difference']
    split={}
    module=runpy.run_path(str(HERE/'erf_source.py'))['DeviceErf']
    pyrev={}
    for side,pat in [('cu13','nvidia/cu13'),('cu12','nvidia/cuda_nvcc')]:
        installed,=(ART/'env'/('nemotron-official-'+side)).glob('lib/python*/site-packages')
        ver=runpy.run_path(str(installed/'torch/version.py'))
        rev=ver['git_version']
        url=f'https://raw.githubusercontent.com/pytorch/pytorch/{rev}/aten/src/ATen/native/cuda/ActivationGeluKernel.cu'
        with urlopen(url,timeout=15) as resp:
            source=resp.read(65537)
        assert 0<len(source)<=65536 and b'::erf(static_cast<opmath_t>(x) * kAlpha)' in source
        engine=module(installed/pat/'nvvm/libdevice/libdevice.10.bc')
        output={}
        try:
            assert engine.evaluate(0.)==0. and engine.evaluate(1.)==float32(math.erf(1.))
            alpha=float32(1/math.sqrt(2))
            for q in codes:
                x=value(q)
                erf=engine.evaluate(float32(x*alpha))
                output[int(q)]=bf16(float32(float32(x*.5)*float32(1+erf)))
            split[side]=output
            pyrev[side]=dict(torch=ver['__version__'],git=rev,kernel=url,source_sha256=sha(source),
                             libdevice_sha256=engine.file_sha256,erff_ir_sha256=engine.ir_sha256)
        finally:
            engine.close()
    assert pyrev['cu13']['source_sha256']==pyrev['cu12']['source_sha256']
    assert pyrev['cu13']['erff_ir_sha256']!=pyrev['cu12']['erff_ir_sha256']
    ref={int(q):bf16((value(q)*.5)*math.erfc(-value(q)/math.sqrt(2))) for q in codes}
    def exact(reference,side,cohort):
        return sum(int(freq[q]) for q in cohort if reference[q]==lut[side][q])
    cmp={}
    for label,cohort in [('all',codes),('changed',diff)]:
        cmp[label]={s:{key:exact(table,s,cohort) for key,table in {'binary64_erfc':ref,**split}.items()} for s in lut}
        cmp[label]['n']=sum(int(freq[q]) for q in cohort)
    details=[dict(input=int(q),value=value(q),n=int(freq[q]),cu13=int(lut['cu13'][q]),cu12=int(lut['cu12'][q]),
                  reference=ref[q],host_libdevice13=split['cu13'][q],host_libdevice12=split['cu12'][q]) for q in diff]
    misses={s:[int(q) for q in codes if split[s][int(q)]!=lut[s][q]] for s in lut}
    absdiff={q:abs(value(lut['cu13'][q])-value(lut['cu12'][q])) for q in codes}
    norm_b=math.fsum(freq[q]*value(lut['cu12'][q])**2 for q in codes)
    error=dict(max_abs=max(absdiff.values()),mean_abs=math.fsum(freq[q]*absdiff[q] for q in diff)/n_total,
               relative_l2_cu12=math.sqrt(math.fsum(freq[q]*absdiff[q]**2 for q in diff)/norm_b),
               max_abs_bf16_code_distance=max(abs(lut['cu13'][q]-lut['cu12'][q]) for q in diff))
    result=dict(error=error,trace='historical EN2002b 30.4 s single-record native CUDA chunk',prior_sha256=sha(PRIOR.read_bytes()),
                code_sha256=sha(Path(__file__).read_bytes()),host_erf_code_sha256=sha((HERE/'erf_source.py').read_bytes()),
                registration_sha256=sha((HERE/'gelu-registration.md').read_bytes()),stacks=pyrev,trace_bindings=dict(cu12=bm,cu13=am),
                unique_input_codes=len(codes),changed_codes=len(diff),n=n_total,differing_elements=n,
                changed_value_range=[min(r['value'] for r in details),max(r['value'] for r in details)],
                reference_matches=cmp,changed=details,unexplained_host_polynomial_codes=misses,
                limitations='Host exp2f substitutes for device approximate exp2. Shipped bitcode is not a wheel link map. No 0.32 s first-op inference.')
    out=HERE/'archived-gelu.json'
    temp=out.with_suffix('.pending')
    temp.write_text(json.dumps(result,indent=1)+'\n')
    temp.replace(out)
    print(len(codes),len(diff),n,result['changed_value_range'],cmp)

if __name__=='__main__':
    run()
