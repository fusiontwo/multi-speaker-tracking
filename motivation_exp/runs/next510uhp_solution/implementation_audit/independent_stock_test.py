"""Independent low-level control: stock aplay/arecord, no legacy imports.

Uses fresh sysfs mapping, actual WAV bytes, no measured spatial templates.
No mixer changes, USB resets, driver detachment, or service restarts.
"""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import re
import subprocess
import time

import numpy as np
import soundfile as sf
from scipy import signal

ROOT = Path(__file__).resolve().parent
PATHS = {0: '1-4.4.3.1.1.1', 1: '1-4.4.3.1.1.2', 4: '1-4.4.3.1.2'}
FREQUENCIES = {'A': [937, 1301, 1889], 'B': [1133, 1597, 2383]}
CASES = [
    ('solo_0_A', [(0, 'A')]), ('solo_1_B', [(1, 'B')]),
    ('solo_4_B', [(4, 'B')]), ('same_01_AB', [(0, 'A'), (1, 'B')]),
    ('same_10_BA', [(1, 'B'), (0, 'A')]),
    ('same_01_BA', [(0, 'B'), (1, 'A')]),
    ('different_04_AB', [(0, 'A'), (4, 'B')]),
    ('silent_0_active_1', [(0, 'silence'), (1, 'B')]),
]

def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2))

def mapping():
    result = {}
    for card in Path('/sys/class/sound').glob('card*'):
        base = (card / 'device').resolve()
        while base.parent != base and not (base / 'idVendor').exists():
            base = base.parent
        if base.name in PATHS.values():
            assert (base / 'idVendor').read_text().strip() == '4c4a'
            assert (base / 'idProduct').read_text().strip() == '4155'
            idx = next(k for k, p in PATHS.items() if p == base.name)
            result[idx] = dict(card=int(card.name[4:]), path=base.name,
                               bus=int((base/'busnum').read_text()),
                               address=int((base/'devnum').read_text()))
    assert set(result) == set(PATHS), result
    assert len({d['card'] for d in result.values()}) == 3
    return result

def idle_and_quiet(devices):
    busy = {str(p): p.read_text() for p in Path('/proc/asound').glob('card*/pcm*/sub*/status')
            if not p.read_text().startswith('closed')}
    if busy:
        raise RuntimeError(f'Existing PCM use: {busy}; no processes stopped')
    mixers = {}
    for idx, d in devices.items():
        s = subprocess.check_output(['amixer', '-c', str(d['card']), 'sget', 'PCM'], text=True)
        levels = [int(v) for v in re.findall(r'\[(\d+)%\]', s)]
        assert levels and max(levels) <= 25, s
        mixers[idx] = s
    return mixers

def prepare(out, probe_frames=5760):
    rng = np.random.default_rng(5101105)
    bank = {}
    for key in ['A', 'B', 'silence']:
        y = np.zeros(6*48000, np.float32)
        if key != 'silence':
            for k, f in enumerate(FREQUENCIES[key]):
                t = 2.5+k
                tone = .012*np.sin(2*np.pi*f*np.arange(9600)/48000)*signal.windows.tukey(9600, .2)
                y[round(t*48000):round(t*48000)+len(tone)] = tone
                p = signal.sosfilt(signal.butter(4, [700, 4500], fs=48000, btype='bandpass', output='sos'), rng.normal(size=probe_frames))
                p *= .04/max(abs(p))
                p *= signal.windows.tukey(len(p), .2)
                j = round((t+.35)*48000)
                y[j:j+len(p)] = p
        sf.write(out/f'{key}.wav', np.column_stack([y, y]), 48000, subtype='PCM_16')
        # Read actual serialized bytes back; never analyze a different in-memory probe.
        actual, rate = sf.read(out/f'{key}.wav', dtype='float32')
        assert rate == 48000 and np.array_equal(actual[:, 0], actual[:, 1])
        if key != 'silence':
            for k in range(3):
                j = round((2.85+k)*48000)
                bank[f'{key}{k}'] = signal.resample_poly(actual[j:j+probe_frames, 0], 1, 3)
    np.savez(out/'probes.npz', **bank)

def run(out, selected=None, probe_frames=5760):
    out.mkdir(exist_ok=False)
    prepare(out,probe_frames)
    devices = mapping()
    mixers = idle_and_quiet(devices)
    captures = [p for p in Path('/proc/asound').glob('card*/id') if 'UMA16' in p.read_text()]
    assert len(captures) == 1
    capture_card = int(captures[0].parent.name[4:])
    cases=[c for c in CASES if selected is None or c[0] in selected]
    dump(out/'protocol.json', dict(devices=devices, mixer_before=mixers, cases=cases,
        capture_card=capture_card, seed=5101105, source_noise_peak=.04, source_tone_peak=.012,
        quiet_hardware_max_percent=25, probe_frames_48k=probe_frames,
        playback_controls_changed=False,
        files={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in out.glob('*.wav')}))
    records = []
    for label, assignments in cases:
        idle_and_quiet(devices)
        assert mapping() == devices, 'Device mapping changed'
        case = out/label
        case.mkdir()
        capture_cmd = ['arecord', '-D', f'hw:{capture_card},0', '-t', 'wav', '-r', '16000', '-c', '16',
                       '-f', 'S32_LE', '-s', '128000', '--fatal-errors', str(case/'raw.wav')]
        children, logs, observations = [], [], []
        try:
            err = (case/'arecord.log').open('w'); logs.append(err)
            rec = subprocess.Popen(capture_cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=err)
            children.append(rec)
            status = Path(f'/proc/asound/card{capture_card}/pcm0c/sub0/status')
            deadline = time.monotonic()+3
            while 'RUNNING' not in status.read_text():
                if rec.poll() is not None or time.monotonic()>deadline:
                    raise RuntimeError('Capture did not start')
                time.sleep(.01)
            capture_start_status = status.read_text()
            time.sleep(.25)
            players = []
            for d, key in assignments:
                cmd = ['aplay', '-D', f'hw:{devices[d]["card"]},0', '--disable-resample', '--disable-format',
                       '--disable-channels', '--disable-softvol', '--fatal-errors', '-v', str(out/f'{key}.wav')]
                log = (case/f'aplay_{d}.log').open('w'); logs.append(log)
                started = time.monotonic()
                p = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=log)
                children.append(p)
                players.append(dict(device=d, key=key, command=cmd, pid=p.pid, launch_monotonic=started))
                time.sleep(.20)
            while rec.poll() is None:
                state = dict(monotonic=time.monotonic(), pcm={})
                for d, _ in assignments:
                    root = Path(f'/proc/asound/card{devices[d]["card"]}/pcm0p/sub0')
                    state['pcm'][str(d)] = {n: (root/n).read_text() for n in ['status', 'hw_params']}
                observations.append(state)
                if time.monotonic()>deadline+10:
                    raise TimeoutError('Bounded capture exceeded')
                time.sleep(.05)
            returncodes = [p.wait(timeout=2) for p in children]
        finally:
            for p in children:
                if p.poll() is None:
                    p.terminate()  # Own diagnostic children only.
                    p.wait(timeout=3)
            for log in logs: log.close()
        row = dict(label=label, assignments=assignments, capture_command=capture_cmd,
                   capture_status=capture_start_status, players=players, returncodes=returncodes,
                   observations=observations)
        dump(case/'run.json', row)
        records.append(dict(label=label, returncodes=returncodes))
        print(label, returncodes, flush=True)
        if any(returncodes): raise RuntimeError('A stock audio utility failed')
    dump(out/'completion.json', dict(cases=records, mixer_after=idle_and_quiet(devices)))

def analyze(out):
    if not (out/'completion.json').exists():
        raise RuntimeError('Wait for all capture files to close before analysis')
    bank = np.load(out/'probes.npz')
    results = []
    protocol=json.loads((out/'protocol.json').read_text())
    for label, assignments in protocol['cases']:
        x, sr = sf.read(out/label/'raw.wav', dtype='float32', always_2d=True)
        assert sr == 16000 and x.shape[1] == 16
        f, t, psd = signal.spectrogram(x, fs=sr, window='hann', nperseg=2048, noverlap=1536, axis=0)
        # psd axes: frequency, microphone, time. Search the full recording.
        tones, codes = {}, {}
        for key in ['A', 'B']:
            tr, cr = [], []
            for k, freq in enumerate(FREQUENCIES[key]):
                power = psd[abs(f-freq) <= 16].sum(axis=0)
                bg = np.median(psd[(abs(f-freq)>45)&(abs(f-freq)<180)],axis=0)*np.sum(abs(f-freq)<=16)+1e-30
                snr = 10*np.log10((power+1e-30)/bg)
                ch, ti = np.unravel_index(np.argmax(power), power.shape)
                tr.append(dict(frequency=freq, power=float(power[ch,ti]), snr_db=float(snr[ch,ti]),
                               time_s=float(t[ti]), channel=int(ch)))
                p = bank[f'{key}{k}']
                c = signal.fftconvolve(x, p[::-1,None], mode='valid', axes=0)
                e = signal.fftconvolve(x*x, np.ones((len(p),1)), mode='valid', axes=0)
                n = abs(c)/np.sqrt(np.maximum(e,1e-20)*np.sum(p*p))
                ti, ch = np.unravel_index(np.argmax(n),n.shape)
                cr.append(dict(ncc=float(n[ti,ch]), time_s=float(ti/sr), channel=int(ch)))
            tones[key], codes[key] = tr, cr
        results.append(dict(label=label, assignments=assignments, frames=len(x), channels=x.shape[1],
            clip_samples=int(np.sum(abs(x)>=.999)), peak_dbfs=(20*np.log10(np.max(abs(x),axis=0)+1e-30)).tolist(),
            tones=tones, codes=codes))
    # Threshold fixed before physical run; raw scores remain available.
    for row in results:
        row['detected_codes'] = [k for k, cr in row['codes'].items()
            if min(r['ncc'] for r in cr)>=.15 and np.ptp(np.array([r['time_s'] for r in cr])-np.arange(3))<.01]
    solo=[r for r in results if r['label'].startswith('solo_')]
    qualified=bool(solo) and all(any(k in r['detected_codes'] for _,k in r['assignments']) for r in solo)
    dump(out/'analysis.json',dict(rows=results, method='Full-recording independent per-channel normalized correlation and spectral peaks; no IR, beamforming, or expected-offset window',
         code_gate='3/3 NCC>=0.15 and 1-second spacing residual range<10ms; tone scores reported separately',
         classification_valid_for_this_run=qualified,
         interpretation='When individual-output controls fail, this detector cannot classify missing outputs. See separate band-limited sequence analysis.'))
    print([(r['label'],r['detected_codes']) for r in results],flush=True)

if __name__ == '__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['run','analyze']);ap.add_argument('out',type=Path)
    ap.add_argument('--cases',nargs='+');ap.add_argument('--all-capture-channels',action='store_true')
    ap.add_argument('--long-probes',action='store_true');a=ap.parse_args()
    if a.mode=='run':
        with (ROOT.parent/'experiments/audio.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            # Explicitly enable all microphones for an independent arecord run;
            # restore the caller's original switches even after an exception.
            controls=[]
            if a.all_capture_channels:
                card=next(p.parent.name[4:] for p in Path('/proc/asound').glob('card*/id') if 'UMA16' in p.read_text())
                idle_and_quiet(mapping())
                for idx in [0,1]:
                    ctl=f'name=Mic Capture Switch,index={idx}'
                    text=subprocess.check_output(['amixer','-c',card,'cget',ctl],text=True)
                    old=re.search(r': values=(.*)',text).group(1).strip()
                    controls.append((ctl,old))
                a.out.mkdir(exist_ok=False)
                dump(a.out/'capture_switch_backup.json',dict(card=card,controls=controls))
                # run() owns the directory creation, so preserve the backup beside it.
                (a.out/'capture_switch_backup.json').rename(a.out.with_suffix('.capture_backup.json'))
                a.out.rmdir()
            try:
                for ctl,old in controls:
                    subprocess.run(['amixer','-c',card,'cset',ctl,','.join(['on']*len(old.split(',')))],check=True,capture_output=True)
                run(a.out.resolve(),a.cases,19200 if a.long_probes else 5760)
            finally:
                for ctl,old in controls:
                    subprocess.run(['amixer','-c',card,'cset',ctl,old],check=True,capture_output=True)
    else: analyze(a.out.resolve())
