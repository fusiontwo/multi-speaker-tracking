"""Separate URB submission placeholders, completion errors and observed audio payloads."""
import collections,json,wave
from pathlib import Path
import numpy as np
import pandas as pd
from hardware_validation import R,dump

def main():
    out=R/'results/usb_stream_isolation';protocol=json.loads((out/'protocol.json').read_text());traces=sorted((R/'results/usb_packet_trace').glob('trace_*.log'))
    if not traces:raise RuntimeError('No USB trace')
    trace=traces[-1];meta=json.loads(trace.with_suffix('.json').read_text())
    address={}
    for d,s in enumerate(protocol['devices']):
        card=s['properties']['alsa.card'];base=Path(f'/sys/class/sound/card{card}/device').resolve()
        while not (base/'devnum').exists() and base.parent!=base:base=base.parent
        address[(int((base/'busnum').read_text()),int((base/'devnum').read_text()))]=d
    payloads={}
    for d in range(10):
        with wave.open(str(out/f'device_{d:02}.wav')) as w:payloads[d]=w.readframes(w.getnframes())
    stats={d:dict(submissions=0,completions=0,submission_errors=0,completion_status=collections.Counter(),iso_error_counts=0,
        printed_packet_status=collections.Counter(),submitted_bytes=0,completed_bytes=0,nonzero_payload_events=0,
        sampled_payloads=0,exact_expected_file_matches=0,cross_file_matches=collections.Counter(),unmatched_samples=0,latencies=[]) for d in range(10)}
    pending={}
    for line in trace.open():
        p=line.split()
        if len(p)<7:continue
        addr=p[3].split(':');key=(int(addr[1]),int(addr[2]))
        if key not in address:continue
        d=address[key];s=stats[d];event=p[2];state=p[4].split(':');ndesc=int(p[5]);idx=6+min(ndesc,5)
        if idx>=len(p):continue
        size=int(p[idx]);status=int(state[0]);now=int(p[1])
        if event=='S':
            s['submissions']+=1;s['submitted_bytes']+=size;pending[p[0]]=now
            # -115 in URB submissions and -18 in not-yet-completed packet descriptors are NOT observed transfer errors.
            if '=' in p:
                raw=bytes.fromhex(''.join(p[p.index('=')+1:]))
                if any(raw):
                    s['nonzero_payload_events']+=1
                    if s['sampled_payloads']<128 and len(raw)>=16:
                        s['sampled_payloads']+=1
                        if raw in payloads[d]:s['exact_expected_file_matches']+=1
                        else:
                            others=[i for i,b in payloads.items() if i!=d and raw in b]
                            if others:
                                for i in others:s['cross_file_matches'][i]+=1
                            else:s['unmatched_samples']+=1
        elif event=='C':
            s['completions']+=1;s['completed_bytes']+=size;s['completion_status'][status]+=1
            if len(state)>3:s['iso_error_counts']+=int(state[3])
            for packet in p[6:idx]:s['printed_packet_status'][int(packet.split(':')[0])]+=1
            if p[0] in pending:s['latencies'].append((now-pending.pop(p[0]))/1000)
        elif event=='E':s['submission_errors']+=1
    rows=[]
    for d,s in stats.items():
        latency=s.pop('latencies');s.update(device=d,usb_path=protocol['devices'][d]['properties'].get('device.bus_path'),
            p95_urb_callback_ms=float(np.percentile(latency,95)) if latency else None,
            p99_urb_callback_ms=float(np.percentile(latency,99)) if latency else None)
        rows.append(s)
    result=dict(trace=str(trace),trace_metadata=meta,devices=rows,
        limitations=['usbmon observes driver-to-host-controller requests and completions, not an electrical wire trace.',
            'Isochronous OUT has no endpoint acknowledgement; successful URB completion does not prove speaker reception/output.',
            'Text trace prints only the first five ISO packet descriptors per URB; error_count summarizes the URB.',
            'Payload validation samples up to 128 nonzero submissions per device; it is not a complete byte-stream reconstruction.'])
    dump(R/'results/usb_packet_analysis.json',result);pd.DataFrame(rows).to_csv(R/'results/usb_packet_analysis.csv',index=False)
    print(json.dumps(rows,indent=2))

if __name__=='__main__':main()
