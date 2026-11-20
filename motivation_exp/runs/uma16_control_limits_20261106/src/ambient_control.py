"""Quiet 44 s static-vs-live gain contrast; no speaker output."""
import json
import re
import subprocess
import time
from pathlib import Path
from control_audit import R, protected, unity, write_control, CONTROLS, dump

out=R/'results/ambient_control'
out.mkdir(exist_ok=False)
with protected('ambient_control') as card:
    unity(card)
    rec=None
    try:
        with (out/'arecord.log').open('w') as log:
            rec=subprocess.Popen(['arecord','-D',f'hw:{card},0','-t','wav','-r','16000','-c','16','-f','S32_LE',
                '--period-size=160','--buffer-size=1600','-s',str(44*16000),'--fatal-errors','-v',str(out/'raw.wav')],
                stdout=subprocess.DEVNULL,stderr=log)
            status=Path(f'/proc/asound/card{card}/pcm0c/sub0/status')
            limit=time.monotonic()+3
            while 'state: RUNNING' not in status.read_text():
                if rec.poll() is not None or time.monotonic()>limit:raise RuntimeError('Capture start failed')
                time.sleep(.005)
            start=float(re.search(r'trigger_time:\s*([\d.]+)',status.read_text()).group(1))
            def wait(t):
                while time.monotonic()<start+t:
                    if rec.poll() is not None:raise RuntimeError('Capture ended early')
                    time.sleep(min(.01,max(0,start+t-time.monotonic())))
            events=[]
            # First 22 seconds remain at unity. Then change only channel 1.
            for i in range(200):
                wait(22+i*.1)
                values=[127]*16;values[0]=103 if i%2==0 else 127
                begin=time.monotonic();actual=write_control(card,CONTROLS[0],','.join(map(str,values)))
                events.append(dict(step=i,start=begin,end=time.monotonic(),values=actual))
            write_control(card,CONTROLS[0],','.join(['127']*16))
            rc=rec.wait(timeout=5)
            dump(out/'run.json',dict(capture_trigger_monotonic=start,capture_returncode=rc,events=events,
                 static_interval_s=[1,21],changing_interval_s=[22,42],speaker_playback=False))
            print('Ambient comparison complete',rc,flush=True)
    finally:
        if rec is not None and rec.poll() is None:rec.terminate();rec.wait(timeout=3)
