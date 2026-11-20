"""Execute a prepared 7 s USBFS pair test only after scoped access approval."""
import concurrent.futures as cf,json,subprocess,time
from pathlib import Path
import numpy as np
from scipy import signal
from common import R,discover,dump,audio_guard,record
from alsa_native import pcm16
from lifecycle_experiments import capture_clock

def prepare():
    out=R/'data/usbfs_pair';out.mkdir(exist_ok=True);rng=np.random.default_rng(51061);bank={};marks=[]
    for d in [0,1]:
        data=np.zeros(7*48000,np.float32)
        for k,t in enumerate([2.2,3.2,4.2,5.2]):
            p=signal.sosfilt(signal.butter(4,[700,4500],fs=48000,btype='bandpass',output='sos'),rng.normal(size=5760))
            p=(.06*p/max(abs(p))*signal.windows.tukey(len(p),.2)).astype(np.float32)
            data[round(t*48000):round(t*48000)+len(p)]=p;key=f'd{d}_{k}';bank[key]=signal.resample_poly(p,1,3);marks.append(dict(key=key,device=d,time=t))
        path=out/f'd{d}.pcm'
        if not path.exists():path.write_bytes(pcm16(data).astype('<i2').tobytes())
    np.savez(out/'probes.npz',**bank);dump(out/'protocol.json',dict(seed=51061,marks=marks,source_peak=.06,rate=48000,channels=2,seconds=7,hardware_volume='25% required',endpoint=3,packet_bytes=192,iso_packets_per_urb=8,urbs_queued_per_device=8))

def execute(reverse=False,reverse_submit=False):
    access=R/'results/usbfs_access';ready=access/'READY'
    if not ready.exists():raise SystemExit('Requires the approved local sudo access helper. Nothing played.')
    label='usbfs_pair_reverse_submit' if reverse_submit else ('usbfs_pair_reverse' if reverse else 'usbfs_pair')
    output=R/'results'/label;output.mkdir(exist_ok=False);devices=discover();capture={};jobs=[];pool=cf.ThreadPoolExecutor(1)
    command=[str(R/'bin/usbfs_pair_test'),'--approved-scoped-detach'];backup={}
    pair=[(0,'1-4.4.3.1.1.1'),(1,'1-4.4.3.1.1.2')]
    if reverse:pair.reverse()
    for d,usb in pair:
        sys=Path('/sys/bus/usb/devices')/usb
        command.extend([str(int((sys/'busnum').read_text())),str(int((sys/'devnum').read_text())),str(R/f'data/usbfs_pair/d{d}.pcm')])
        backup[usb]=subprocess.check_output(['amixer','-c',devices[d]['properties']['alsa.card'],'sget','PCM'],text=True)
    if reverse_submit:command.append('--reverse-submit')
    dump(output/'protocol.json',dict(command=command,backup_mixer=backup,device_mapping=devices,scope='Only device indices 0 and 1; temporary audio interface detach; no resets; no module unload'))
    def begin():
        capture.update(capture_clock());jobs.append(pool.submit(subprocess.run,command,capture_output=True,text=True,timeout=25))
    try:
        with audio_guard():
            raw=record(label,12,begin);result=jobs[0].result()
        dump(output/'run.json',dict(raw=str(raw),capture=capture,returncode=result.returncode,stdout=result.stdout,stderr=result.stderr))
    finally:
        pool.shutdown(wait=True)
        # Rebinding may create different ALSA card numbers. Restore by USB path.
        restoration=[]
        for usb in backup:
            base=Path('/sys/bus/usb/devices')/usb
            cards=[]
            for _ in range(30):
                cards=list(base.glob(usb+':1.0/sound/card*'))
                if cards:break
                time.sleep(.1)
            for card in cards:
                r=subprocess.run(['amixer','-c',card.name[4:],'sset','PCM','25%'],capture_output=True,text=True)
                restoration.append(dict(path=usb,card=card.name,result=r.returncode,output=r.stdout,error=r.stderr))
            if not cards:restoration.append(dict(path=usb,error='ALSA interface did not return; restore manually by rebind of this device only'))
        dump(output/'restoration.json',restoration)
        try:(access/'DONE').write_text('Transport experiment finished; restore original ACLs.')
        except PermissionError:
            dump(output/'access_cleanup_pending.json',dict(reason='Initial helper folder was root-owned; cannot write DONE. Driver and quiet-volume restoration finished. Helper will restore ACLs at its original 10-minute deadline.',ready=json.loads(ready.read_text())))

if __name__=='__main__':
    import sys
    if '--prepare' in sys.argv:prepare()
    elif '--execute-approved' in sys.argv:execute('--reverse' in sys.argv,'--reverse-submit' in sys.argv)
    else:raise SystemExit('Use --prepare (silent) or --execute-approved after consent and access setup.')
