"""Run the two installed scalar erff polynomial definitions on the host for a diagnostic."""
import ctypes as c
import ctypes.util
import hashlib
from pathlib import Path
import re


class DeviceErf:
    def __init__(self,path):
        self.library=c.CDLL(ctypes.util.find_library('LLVM-20'))
        self.context=self.call('LLVMContextCreate',c.c_void_p,[])()
        ptr=c.c_void_p
        out=c.POINTER(ptr)
        buf=ptr()
        mod=ptr()
        raw=Path(path).read_bytes()
        self.file_sha256=hashlib.sha256(raw).hexdigest()
        buf=self.call('LLVMCreateMemoryBufferWithMemoryRangeCopy',ptr,[c.c_char_p,c.c_size_t,c.c_char_p])(raw,len(raw),b'libdevice')
        rc=self.call('LLVMParseBitcodeInContext2',c.c_int,[ptr,ptr,out])(self.context,buf,c.byref(mod))
        if rc:
            raise ValueError('Invalid installed libdevice bitcode')
        self.call('LLVMDisposeMemoryBuffer',None,[ptr])(buf)
        function=self.call('LLVMGetNamedFunction',ptr,[ptr,c.c_char_p])(mod,b'__nv_erff')
        if not function:
            raise ValueError('libdevice has no __nv_erff')
        printed=self.call('LLVMPrintValueToString',ptr,[ptr])(function)
        ir=c.string_at(printed).decode()
        self.ir_sha256=hashlib.sha256(ir.encode()).hexdigest()
        self.call('LLVMDisposeMessage',None,[ptr])(printed)
        self.call('LLVMDisposeModule',None,[ptr])(mod)
        callees=set(re.findall(r'call \w+ @([^ (]+)',ir))
        aliases={'llvm.nvvm.fabs.ftz.f':'llvm.fabs.f32','llvm.nvvm.fabs.f':'llvm.fabs.f32',
                 'llvm.nvvm.fma.rn.ftz.f':'llvm.fma.f32','llvm.nvvm.fma.rn.f':'llvm.fma.f32',
                 'llvm.nvvm.ex2.approx.ftz.f':'host_exp2f'}
        assert callees<=aliases.keys()|{'__nvvm_reflect','llvm.copysign.f32'}
        ir=re.sub(r' #\d+', '',ir)
        for name,other in aliases.items():
            ir=ir.replace('@'+name+'(', '@'+other+'(')
        ir=re.sub(r'call i32 @__nvvm_reflect\(ptr @[^)]+\)', 'add i32 0, 0',ir)
        assert '__nvvm_reflect' not in ir and 'llvm.nvvm.' not in ir
        prelude=('declare float @llvm.fabs.f32(float)\n'
                 'declare float @llvm.fma.f32(float,float,float)\n'
                 'declare float @llvm.copysign.f32(float,float)\n'
                 'declare float @host_exp2f(float)\n')
        body=(prelude+ir).encode()
        buf=self.call('LLVMCreateMemoryBufferWithMemoryRangeCopy',ptr,[c.c_char_p,c.c_size_t,c.c_char_p])(body,len(body),b'host-erf')
        err=ptr()
        rc=self.call('LLVMParseIRInContext',c.c_int,[ptr,ptr,out,out])(self.context,buf,c.byref(mod),c.byref(err))
        if rc:
            raise ValueError(c.string_at(err).decode())
        for name in ['LLVMLinkInMCJIT','LLVMInitializeX86TargetInfo','LLVMInitializeX86Target','LLVMInitializeX86TargetMC','LLVMInitializeX86AsmPrinter']:
            self.call(name,None,[])()
        libm=c.CDLL(ctypes.util.find_library('m'))
        self.call('LLVMAddSymbol',None,[c.c_char_p,ptr])(b'host_exp2f',c.cast(libm.exp2f,ptr))
        engine=ptr()
        rc=self.call('LLVMCreateExecutionEngineForModule',c.c_int,[out,ptr,out])(c.byref(engine),mod,c.byref(err))
        if rc:
            raise RuntimeError(c.string_at(err).decode())
        self.engine=engine
        address=self.call('LLVMGetFunctionAddress',c.c_uint64,[ptr,c.c_char_p])(engine,b'__nv_erff')
        assert address
        self.evaluate=c.CFUNCTYPE(c.c_float,c.c_float)(address)

    def call(self,name,ret,params):
        f=getattr(self.library,name)
        f.restype=ret
        f.argtypes=params
        return f

    def close(self):
        self.call('LLVMDisposeExecutionEngine',None,[c.c_void_p])(self.engine)
        self.call('LLVMContextDispose',None,[c.c_void_p])(self.context)
