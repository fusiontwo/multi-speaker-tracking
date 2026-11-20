"""Run locally with sudo AFTER approval. Temporarily grant USBFS access only
to two measured Jieli speakers. Original ACLs are held in memory and restored.
No driver detaches occur here; the reviewed unprivileged C test performs those.
"""
import json,os,pwd,signal,subprocess,time
from pathlib import Path

def main():
    if os.geteuid()!=0 or not os.environ.get('SUDO_UID'):raise SystemExit('Run with sudo from the normal user terminal.')
    root=Path(__file__).resolve().parents[1];uid=int(os.environ['SUDO_UID']);user=pwd.getpwuid(uid).pw_name
    folder=root/'results/usbfs_access';folder.mkdir(exist_ok=True)
    os.chown(folder,uid,-1)
    ready=folder/'READY';done=folder/'DONE'
    if ready.exists():raise SystemExit('An existing access session must finish first.')
    if done.exists():done.unlink()
    snapshots=[];nodes=[];stopped=False
    def stop(*_):
        nonlocal stopped;stopped=True
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    for usbpath in ['1-4.4.3.1.1.1','1-4.4.3.1.1.2']:
        d=Path('/sys/bus/usb/devices')/usbpath
        if d.joinpath('idVendor').read_text().strip()!='4c4a' or d.joinpath('idProduct').read_text().strip()!='4155':raise SystemExit('Expected target speaker changed.')
        bus=int(d.joinpath('busnum').read_text());addr=int(d.joinpath('devnum').read_text())
        nodes.append(Path(f'/dev/bus/usb/{bus:03d}/{addr:03d}'))
    try:
        for node in nodes:
            snapshots.append(subprocess.check_output(['/usr/bin/getfacl','-p',str(node)],text=True))
            subprocess.run(['/usr/bin/setfacl','-m',f'u:{user}:rw',str(node)],check=True)
        info=dict(uid=uid,nodes=[str(x) for x in nodes],expires_unix=time.time()+600,purpose='One approved two-speaker USBFS transport comparison')
        ready.write_text(json.dumps(info));os.chown(ready,uid,-1)
        print('READY: only the two target USB device nodes are accessible for 10 minutes. Keep this terminal open.',flush=True)
        deadline=time.monotonic()+600
        while not stopped and not done.exists() and time.monotonic()<deadline:time.sleep(.25)
    finally:
        failures=[]
        for snapshot in snapshots:
            r=subprocess.run(['/usr/bin/setfacl','--restore=-'],input=snapshot,text=True,capture_output=True)
            if r.returncode:failures.append(r.stderr)
        if ready.exists():ready.unlink()
        (folder/'RESTORED.json').write_text(json.dumps(dict(time=time.time(),failures=failures)))
        print('Original USB access restored.',failures,flush=True)

if __name__=='__main__':main()
