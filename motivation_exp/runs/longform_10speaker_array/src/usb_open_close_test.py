"""Open/close intervention with silent competitor and a different-hub control.

No mixer or system configuration changes. Uses native 48 kHz stereo PCM.
"""
import concurrent.futures as cf
import json
import subprocess
import threading
import time

import numpy as np
import soundfile as sf
from scipy import signal

from hardware_validation import R, discover, dump, hw, peak
from usb_stream_isolation_test import tone_measure


def run(label, a, b, sinks):
    out = R / 'results/usb_open_close' / label
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'protocol.json').exists():
        raise RuntimeError('Refusing to overwrite previous experiment')
    cfg = np.load(R / 'data/calibration/templates.npz')
    events = [dict(device=a, start=0, length=16, times=[2, 4, 8, 10, 12, 14], name='first'),
              dict(device=b, start=6, length=22, times=[5.4, 7.4, 9.4, 11.4, 13.4, 15.4, 17.4, 19.4], name='competitor'),
              dict(device=a, start=22, length=5, times=[1, 3], name='reopen')]
    for e in events:
        y = np.zeros(e['length'] * 48000, np.float32)
        p = signal.resample_poly(cfg['probes'][e['device']], 3, 1)
        for t in e['times']:
            i = round(t * 48000)
            y[i:i+len(p)] = p
            tt = np.arange(12000) / 48000
            i = round((t + .35) * 48000)
            y[i:i+len(tt)] = .04 * np.sin(2*np.pi*cfg['frequencies'][e['device']]*tt) * signal.windows.tukey(len(tt), .15)
        e['file'] = str(out / (e['name'] + '.wav'))
        sf.write(e['file'], np.repeat(y[:, None], 2, axis=1), 48000, subtype='PCM_16')
    dump(out/'protocol.json', dict(label=label, first=a, competitor=b, devices=sinks, events=events,
         capture_seconds=32, description='Competitor opens at 6 s, stays digitally silent for 5.4 s. First closes at 16 s and reopens at 22 s. No overlapping code probes.'))
    pool = cf.ThreadPoolExecutor(4)
    anchor = []
    jobs = []
    monitor = []
    stop = threading.Event()

    def play(e):
        stop.wait(max(0, anchor[0]+e['start']-time.perf_counter()))
        command = ['aplay', '-D', f'hw:{sinks[e["device"]]["properties"]["alsa.card"]},0',
                   '--disable-resample', '--disable-format', '--disable-channels', '--disable-softvol', '--fatal-errors', '-v', e['file']]
        start = time.perf_counter()-anchor[0]
        p = subprocess.run(command, capture_output=True, text=True, timeout=e['length']+5)
        return dict(**e, actual_start=start, actual_end=time.perf_counter()-anchor[0], command=command, returncode=p.returncode, stderr=p.stderr)

    def watch():
        while not stop.wait(.25):
            row = dict(time=time.perf_counter()-anchor[0], pcm={})
            for d in [a,b]:
                card=sinks[d]['properties']['alsa.card']
                path=__import__('pathlib').Path(f'/proc/asound/card{card}/pcm0p/sub0/status')
                row['pcm'][str(d)]=path.read_text()
            monitor.append(row)

    def begin():
        anchor.append(time.perf_counter())
        jobs.extend(pool.submit(play,e) for e in events)
        pool.submit(watch)

    try:
        raw=hw.record('open_close_'+label,32,begin)
        timings=[j.result() for j in jobs]
    finally:
        stop.set()
        pool.shutdown(wait=True)
    dump(out/'run.json',dict(raw=str(raw),timings=timings,streams=monitor))
    x,sr=sf.read(raw,dtype='float32',always_2d=True)
    rows=[]
    for e in timings:
        d=e['device']
        for t in e['times']:
            code=peak(x,cfg['probes'][d],e['actual_start']+t)
            tone=tone_measure(x,sr,float(cfg['frequencies'][d]),e['actual_start']+t+.35)
            old=json.loads((R/f'results/hardware/isolated_{d:02}.json').read_text())['rows'][d]['tones'][0]['power']
            relative=float(10*np.log10((tone['power']+1e-30)/old))
            rows.append(dict(event=e['name'],device=d,expected=e['actual_start']+t,code=code,tone=tone,
                             tone_relative_db=relative,code_present=code['ncc']>.15,tone_present=bool(tone['snr_db']>10 and relative>-20)))
    result=dict(label=label,raw=str(raw),rows=rows)
    dump(out/'result.json',result)
    print(label,[(v['device'],round(v['expected'],1),round(v['code']['ncc'],3),v['tone_present']) for v in rows],flush=True)
    return result


if __name__=='__main__':
    sinks=discover()
    assert len(sinks)==10
    results=[run(label,a,b,sinks) for label,a,b in [('same_0_1',0,1),('same_1_0',1,0),('different_0_4',0,4)]]
    dump(R/'results/usb_open_close/summary.json',results)
