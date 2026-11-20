"""Privileged, filtered USB-audio trace. Never records keyboard/camera/other-device URBs.
Run with sudo locally. Waits for an unprivileged trigger, then records only UACDemo
isochronous output endpoint 3. Does not change drivers, mixer, or USB connections.
"""
import argparse,json,os,select,subprocess,time
from pathlib import Path
R=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser();p.add_argument('--seconds',type=int,default=30);p.add_argument('--wait-seconds',type=int,default=7200);a=p.parse_args()
if os.geteuid()!=0:raise SystemExit('Run locally with sudo: usbmon requires administrator access.')
if not 1<=a.seconds<=120 or not 0<=a.wait_seconds<=7200:raise SystemExit('Invalid bounded duration')
subprocess.run(['modprobe','usbmon'],check=True)
out=R/'results/usb_packet_trace';out.mkdir(exist_ok=True)
ready=out/'READY';trigger=R/'experiments/usb_trace_start.signal'
ready.write_text('Filtered usbmon collector is ready; waiting for explicit experiment trigger.\n')
print('READY. Waiting for the experiment trigger; no USB traffic is saved while waiting.',flush=True)
deadline=time.monotonic()+a.wait_seconds
while not trigger.exists():
    if time.monotonic()>deadline:raise SystemExit('No experiment trigger before timeout.')
    time.sleep(.5)
devices={}
for q in Path('/sys/bus/usb/devices').iterdir():
    try:
        if q.joinpath('idVendor').read_text().strip()=='4c4a' and q.joinpath('idProduct').read_text().strip()=='4155':
            devices[(int((q/'busnum').read_text()),int((q/'devnum').read_text()))]=q.name
    except (FileNotFoundError,NotADirectoryError):continue
if not devices:raise SystemExit('No target UACDemo devices found.')
metadata={'devices':[{'bus':b,'address':d,'path':v} for (b,d),v in devices.items()],
          'filter':'isochronous OUT endpoint 3 on enumerated 4c4a:4155 devices only',
          'started_unix':time.time(),'requested_seconds':a.seconds}
files={b:os.open(f'/sys/kernel/debug/usb/usbmon/{b}u',os.O_RDONLY|os.O_NONBLOCK) for b in sorted({b for b,d in devices})}
buffers={fd:b'' for fd in files.values()}
name=out/f'trace_{int(time.time())}.log';deadline=time.monotonic()+a.seconds;kept=0
with name.open('x') as w:
    while time.monotonic()<deadline:
        ready_f,_,_=select.select(list(files.values()),[],[],min(1,max(0,deadline-time.monotonic())))
        for fd in ready_f:
            try:chunk=os.read(fd,65536)
            except BlockingIOError:continue
            buffers[fd]+=chunk
            lines=buffers[fd].split(b'\n');buffers[fd]=lines.pop()
            for raw in lines:
                line=raw.decode('ascii',errors='replace');parts=line.split()
                if len(parts)<5:continue
                addr=parts[3].split(':')
                if len(addr)==4 and addr[0]=='Zo':
                    try:bus,dev,ep=map(int,addr[1:])
                    except ValueError:continue
                    if (bus,dev) in devices and ep==3:w.write(line+'\n');kept+=1
for fd in files.values():os.close(fd)
metadata.update(ended_unix=time.time(),lines=kept,trace=str(name))
name.with_suffix('.json').write_text(json.dumps(metadata,indent=2));os.chmod(name,0o644);os.chmod(name.with_suffix('.json'),0o644)
ready.unlink(missing_ok=True);print('DONE',name,kept,flush=True)
