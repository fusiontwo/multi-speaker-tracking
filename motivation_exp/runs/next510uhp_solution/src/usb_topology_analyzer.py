"""Read actual topology, binary descriptors, formats and runtime PM state."""
import json,re,subprocess
from pathlib import Path
from common import R,discover,dump

def info(p):
    keys=['idVendor','idProduct','bcdDevice','bcdUSB','bDeviceClass','bDeviceProtocol','speed','busnum','devnum','product','bMaxPower','bmAttributes','power/control','power/runtime_status','power/autosuspend_delay_ms']
    return {k:(p/k).read_text().strip() for k in keys if (p/k).exists()}

def descriptors(p):
    data=(p/'descriptors').read_bytes();rows=[];i=0;interface=None
    while i+2<=len(data) and data[i]>=2:
        b=data[i:i+data[i]];typ=b[1]
        if typ==4 and len(b)>=9:
            interface=dict(number=b[2],alternate=b[3],endpoints=b[4],cls=b[5],subclass=b[6],protocol=b[7]);rows.append(dict(type='interface',**interface))
        elif typ==5 and len(b)>=7:
            rows.append(dict(type='endpoint',interface=interface,address=b[2],attributes=b[3],max_packet_bytes=int.from_bytes(b[4:6],'little'),interval=b[6]))
        elif typ==0x24 and len(b)>=5 and b[2]==1 and interface and interface['subclass']==1:
            rows.append(dict(type='audio_control_header',bcdADC=f'{int.from_bytes(b[3:5],"little"):04x}'))
        i+=b[0]
    return rows

def analyze():
    speakers=[]
    for i,s in enumerate(discover()):
        card=s['properties']['alsa.card'];node=Path(f'/sys/class/sound/card{card}/device').resolve().parent
        ancestors=[]
        for q in node.parents:
            if (q/'idVendor').exists():ancestors.append(dict(path=q.name,**info(q)))
        hub=next((q for q in ancestors if q.get('bDeviceClass')=='09'),None)
        speakers.append(dict(index=i,card=card,persistent_path=s['properties']['device.bus_path'],usb_path=node.name,
            nearest_hub=hub['path'] if hub else None,device=info(node),ancestors=ancestors,descriptors=descriptors(node),
            advertised_audio=Path(f'/proc/asound/card{card}/stream0').read_text(),
            physical_angle_deg=None,physical_angle_status='USB-path-to-angle mapping remains unverified'))
    groups={}
    for s in speakers:groups.setdefault(s['nearest_hub'],[]).append(s['index'])
    commands={}
    for name,cmd in [('tree',['lsusb','-t']),('module',['modinfo','snd_usb_audio']),('kernel',['uname','-a']),('journal',['journalctl','-k','--since','-10min','--no-pager'])]:
        q=subprocess.run(cmd,capture_output=True,text=True);commands[name]=dict(command=cmd,returncode=q.returncode,stdout=q.stdout,stderr=q.stderr)
    params={p.name:p.read_text().strip() for p in Path('/sys/module/snd_usb_audio/parameters').glob('*')}
    result=dict(speakers=speakers,groups=groups,commands=commands,module_parameters=params,
        native_payload=dict(rate=48000,channels=2,bits=16,bytes_per_second_per_device=192000,bits_per_second_per_device=1536000,
            bytes_per_1ms_frame=192,ten_devices_payload_Mbps=15.36,
            limitation='Payload only. Packet, split-transaction, TT and scheduling overheads are not included. Changing input WAV to mono/16 kHz does not change the native endpoint format.'),
        branch_capacity=dict(type='empirical observed audio limit, not a USB-standard theorem',streams_per_branch=1),
        hardware_bandwidth_reservation='Actual xHCI endpoint context reservation not accessible in this unprivileged snapshot; endpoint descriptors and previous usbmon timing retained.')
    return result

if __name__=='__main__':
    result=analyze();dump(R/'results/topology.json',result)
    print('Groups',result['groups']);print('Native payload',result['native_payload'])
