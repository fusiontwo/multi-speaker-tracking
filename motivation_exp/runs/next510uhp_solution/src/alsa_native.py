"""Small ctypes ALSA PCM backend with explicit prepare/start/drain/drop.

No driver/module/mixer changes. Native 48 kHz stereo S16_LE only.
Errors are recorded/raised, never hidden by automatic recover-and-skip.
"""
import ctypes as c
import ctypes.util
import time
import numpy as np

L=c.CDLL(ctypes.util.find_library('asound'))
P=c.c_void_p;U=c.c_ulong;I=c.c_int

def bind(name,args,ret=I):
    f=getattr(L,name);f.argtypes=args;f.restype=ret;return f

errstr=bind('snd_strerror',[I],c.c_char_p)
version=bind('snd_asoundlib_version',[],c.c_char_p)
open_pcm=bind('snd_pcm_open',[c.POINTER(P),c.c_char_p,I,I])
close_pcm=bind('snd_pcm_close',[P])
hw_malloc=bind('snd_pcm_hw_params_malloc',[c.POINTER(P)])
hw_free=bind('snd_pcm_hw_params_free',[P],None)
hw_any=bind('snd_pcm_hw_params_any',[P,P])
hw_access=bind('snd_pcm_hw_params_set_access',[P,P,I])
hw_format=bind('snd_pcm_hw_params_set_format',[P,P,I])
hw_channels=bind('snd_pcm_hw_params_set_channels',[P,P,c.c_uint])
hw_rate=bind('snd_pcm_hw_params_set_rate',[P,P,c.c_uint,I])
hw_period=bind('snd_pcm_hw_params_set_period_size_near',[P,P,c.POINTER(U),c.POINTER(I)])
hw_buffer=bind('snd_pcm_hw_params_set_buffer_size_near',[P,P,c.POINTER(U)])
hw_apply=bind('snd_pcm_hw_params',[P,P])
sw_malloc=bind('snd_pcm_sw_params_malloc',[c.POINTER(P)])
sw_free=bind('snd_pcm_sw_params_free',[P],None)
sw_current=bind('snd_pcm_sw_params_current',[P,P])
sw_boundary=bind('snd_pcm_sw_params_get_boundary',[P,c.POINTER(U)])
sw_start=bind('snd_pcm_sw_params_set_start_threshold',[P,P,U])
sw_stop=bind('snd_pcm_sw_params_set_stop_threshold',[P,P,U])
sw_avail=bind('snd_pcm_sw_params_set_avail_min',[P,P,U])
sw_apply=bind('snd_pcm_sw_params',[P,P])
prepare_pcm=bind('snd_pcm_prepare',[P])
start_pcm=bind('snd_pcm_start',[P])
drop_pcm=bind('snd_pcm_drop',[P])
drain_pcm=bind('snd_pcm_drain',[P])
state_pcm=bind('snd_pcm_state',[P])
write_pcm=bind('snd_pcm_writei',[P,P,U],c.c_long)
avail_pcm=bind('snd_pcm_avail_update',[P],c.c_long)
delay_pcm=bind('snd_pcm_delay',[P,c.POINTER(c.c_long)])
wait_pcm=bind('snd_pcm_wait',[P,I])
release_pcm=bind('snd_pcm_hw_free',[P])

def check(result,what):
    if result<0:raise RuntimeError(f'{what}: {result} {errstr(result).decode()}')
    return result

class PCM:
    def __init__(self,device,period=240,buffer=960,freewheel=False):
        self.handle=P();self.events=[];self.closed=False;self.device=device
        self._call('open',lambda:open_pcm(c.byref(self.handle),device.encode(),0,1))
        h=P();check(hw_malloc(c.byref(h)),'hw malloc')
        try:
            t=time.monotonic()
            for name,fn,args in [('any',hw_any,()),('access',hw_access,(3,)),('format',hw_format,(2,)),('channels',hw_channels,(2,)),('rate',hw_rate,(48000,0))]:
                check(fn(self.handle,h,*args),name)
            per=U(period);direction=I(0);buf=U(buffer)
            check(hw_period(self.handle,h,c.byref(per),c.byref(direction)),'period')
            check(hw_buffer(self.handle,h,c.byref(buf)),'buffer')
            check(hw_apply(self.handle,h),'hw apply')
            self.period=per.value;self.buffer=buf.value
            self.events.append(dict(operation='hw_params',start=t,end=time.monotonic(),period=self.period,buffer=self.buffer))
        except BaseException:
            close_pcm(self.handle);self.closed=True;raise
        finally:hw_free(h)
        sw=P();check(sw_malloc(c.byref(sw)),'sw malloc')
        try:
            check(sw_current(self.handle,sw),'sw current');boundary=U()
            check(sw_boundary(sw,c.byref(boundary)),'boundary')
            check(sw_start(self.handle,sw,boundary),'explicit start threshold')
            check(sw_stop(self.handle,sw,boundary if freewheel else self.buffer),'stop threshold')
            check(sw_avail(self.handle,sw,self.period),'avail min')
            check(sw_apply(self.handle,sw),'sw apply')
        except BaseException:
            close_pcm(self.handle);self.closed=True;raise
        finally:sw_free(sw)
        try:self._call('prepare',lambda:prepare_pcm(self.handle))
        except BaseException:
            close_pcm(self.handle);self.closed=True;raise

    def _call(self,name,fn):
        start=time.monotonic();ret=fn();end=time.monotonic()
        self.events.append(dict(operation=name,start=start,end=end,result=int(ret)))
        return check(ret,name)

    def write(self,a):
        a=np.ascontiguousarray(a,dtype=np.int16)
        assert a.ndim==2 and a.shape[1]==2
        ret=write_pcm(self.handle,a.ctypes.data,len(a))
        if ret==-11:return 0
        return check(ret,'write')

    def avail(self):return check(avail_pcm(self.handle),'avail')
    def start(self):return self._call('start',lambda:start_pcm(self.handle))
    def prepare(self):return self._call('prepare',lambda:prepare_pcm(self.handle))
    def drop(self):return self._call('drop',lambda:drop_pcm(self.handle))
    def release(self):return self._call('hw_free',lambda:release_pcm(self.handle))
    def state(self):return int(state_pcm(self.handle))
    def delay(self):
        d=c.c_long();check(delay_pcm(self.handle,c.byref(d)),'delay');return d.value
    def drain(self,timeout=2):
        start=time.monotonic()
        while True:
            if state_pcm(self.handle)==1:
                r=0;break
            r=drain_pcm(self.handle)
            if r!=-11:break
            if time.monotonic()-start>timeout:raise TimeoutError('PCM drain deadline exceeded')
            time.sleep(.0005)
        self.events.append(dict(operation='drain',start=start,end=time.monotonic(),result=int(r)))
        check(r,'drain')
    def close(self):
        if not self.closed:
            try:self._call('drop',lambda:drop_pcm(self.handle))
            finally:
                self._call('close',lambda:close_pcm(self.handle));self.closed=True

def pcm16(mono):
    return np.repeat(np.rint(np.clip(mono,-.999,.999)*32767).astype(np.int16)[:,None],2,axis=1)
