"""Absolute-time speech-event scheduler with explicit PCM lifecycle.

Default rejects known branch conflicts. Diagnostic mode submits every original
event at its original time and reports conflicts; it never serializes overlap.
"""
import concurrent.futures as cf
import dataclasses,json,time,threading
import numpy as np
from common import wait_until
from alsa_native import PCM,pcm16

@dataclasses.dataclass
class Event:
    id:str
    speaker:str
    device:int
    start:float
    audio:np.ndarray
    sample_rate:int=48000
    metadata:dict=dataclasses.field(default_factory=dict)
    @property
    def end(self):return self.start+len(self.audio)/self.sample_rate

def conflicts(events,branches,guard=0):
    result=[];ordered=sorted(events,key=lambda x:x.start)
    for i,a in enumerate(ordered):
        for b in ordered[i+1:]:
            if b.start>=a.end+guard:break
            if branches[a.device]==branches[b.device] and a.device!=b.device:
                result.append(dict(a=a.id,b=b.id,start=max(a.start,b.start),end=min(a.end,b.end),
                    audio_overlap_s=max(0,min(a.end,b.end)-max(a.start,b.start)),guard_s=guard))
            if a.device==b.device and b.start<a.end:
                raise ValueError('Same-device events must be merged before scheduling')
    return result

def resource_conflicts(events,branches,profile):
    """Conservative reservation includes setup, active silence, and close time."""
    intervals=[]
    for e in events:
        p=profile.get(str(e.device),{})
        delay=p.get('acoustic_delay_s',0)
        intervals.append(dict(id=e.id,device=e.device,branch=branches[e.device],
            start=e.start-delay-p.get('warmup_s',0)-p.get('prepare_lead_s',.05),
            end=e.end-delay+p.get('close_guard_s',.05)))
    result=[];intervals.sort(key=lambda a:a['start'])
    for i,a in enumerate(intervals):
        for b in intervals[i+1:]:
            if b['start']>=a['end']:break
            if a['branch']==b['branch']:
                result.append(dict(a=a['id'],b=b['id'],start=b['start'],end=min(a['end'],b['end']),
                                   same_device=a['device']==b['device']))
    return result

class Scheduler:
    def __init__(self,devices,branches,latency_profile,diagnostic=False,backend='hw',period=240,buffer=960):
        self.devices=devices;self.branches=branches;self.profile=latency_profile
        self.diagnostic=diagnostic;self.backend=backend;self.period=period;self.buffer=buffer
        self.cancel=threading.Event()

    def stop(self):self.cancel.set()

    def play(self,events,epoch=None):
        # The native backend always consumes 48 kHz mono sources expanded to
        # stereo. Reject other rates instead of silently changing their timing.
        events=list(events)
        for e in events:
            if e.sample_rate!=48000:
                raise ValueError(f'{e.id}: resample to 48000 Hz before scheduling; got {e.sample_rate}')
            if e.device not in self.branches or not 0<=e.device<len(self.devices):
                raise ValueError(f'{e.id}: unknown playback device {e.device}')
            a=np.asarray(e.audio)
            if a.ndim!=1 or not a.size or not np.all(np.isfinite(a)):
                raise ValueError(f'{e.id}: audio must be nonempty finite mono samples')
            if not np.isfinite(e.start) or e.start<0:
                raise ValueError(f'{e.id}: invalid timeline start')
        c=conflicts(events,self.branches)
        reservations=resource_conflicts(events,self.branches,self.profile)
        if not self.diagnostic:
            if any(not self.profile.get(str(e.device),{}).get('validated',False) for e in events):
                raise RuntimeError('Acoustic startup profiles are unvalidated; measurement runs require diagnostic mode')
            if c or reservations:raise RuntimeError(f'{len(c)} audio conflicts and {len(reservations)} resource conflicts; refusing to alter/drop/serialize original events')
        epoch=time.monotonic()+.5 if epoch is None else epoch
        results=[]
        def worker(e):
            profile=self.profile.get(str(e.device),{})
            correction=float(profile.get('acoustic_delay_s',0))
            lead=float(profile.get('prepare_lead_s',.05))
            warmup=float(profile.get('warmup_s',0))
            desired=epoch+e.start-correction
            # Warm-up is explicitly included in resource checks by the caller.
            # Silence is pre-roll only; speech samples and timeline are intact.
            data=pcm16(e.audio)
            if warmup:data=np.concatenate([np.zeros((round(warmup*48000),2),np.int16),data])
            start=desired-warmup
            log=dict(id=e.id,speaker=e.speaker,device=e.device,target_start=e.start,target_end=e.end,
                     requested_start_monotonic=start,calibration=profile,errors=[])
            p=None
            try:
                wait_until(start-lead,self.cancel)
                p=PCM(f'{self.backend}:{self.devices[e.device]["properties"]["alsa.card"]},0',self.period,self.buffer)
                count=p.write(data[:p.buffer]);log['ready_monotonic']=time.monotonic()
                wait_until(start,self.cancel);p.start();log['trigger_monotonic']=time.monotonic()
                log['trigger_deadline_error_s']=log['trigger_monotonic']-start
                while count<len(data):
                    if self.cancel.is_set():raise RuntimeError('Playback cancelled; submitted audio is incomplete')
                    avail=p.avail()
                    if avail:count+=p.write(data[count:count+min(avail,p.buffer)])
                    else:time.sleep(.0005)
                log['submitted_frames']=count;p.drain(timeout=3)
            except BaseException as exc:log['errors'].append(repr(exc))
            finally:
                if p:
                    try:p.close()
                    except BaseException as exc:log['errors'].append(repr(exc))
                    log['pcm_events']=p.events
                log['closed_monotonic']=time.monotonic()
            return log
        # One worker per hardware device prevents thread exhaustion during bursts.
        # Same-device jobs are sequential but never shifted deliberately; any late
        # trigger is recorded as a deadline failure.
        pools={d:cf.ThreadPoolExecutor(1) for d in range(len(self.devices))}
        try:
            jobs=[pools[e.device].submit(worker,e) for e in sorted(events,key=lambda x:x.start)]
            results=[j.result() for j in jobs]
        except BaseException:
            self.stop()
            for job in jobs:job.cancel()
            raise
        finally:
            for pool in pools.values():pool.shutdown(wait=True)
        return dict(epoch=epoch,conflicts=c,resource_conflicts=reservations,events=results,diagnostic=self.diagnostic,
                    policy='No overlap serialization, no omitted or delayed reference events. Runtime deadline errors and acoustic failures remain failures.')
