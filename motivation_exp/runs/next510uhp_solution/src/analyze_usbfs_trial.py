"""Acoustic and restoration audit for the scoped direct-USB experiments."""
import argparse,json,re
import numpy as np
import soundfile as sf
from common import R,dump
from uma16_playback_validator import matched_curve,prepare_template

def main():
    ap=argparse.ArgumentParser();ap.add_argument('label');args=ap.parse_args();out=R/'results'/args.label
    run=json.loads((out/'run.json').read_text());prot=json.loads((R/'data/usbfs_pair/protocol.json').read_text());bank=np.load(R/'data/usbfs_pair/probes.npz');x,sr=sf.read(run['raw'],dtype='float32')
    anchor=float(re.search(r'submitted monotonic=([\d.]+)',run['stderr']).group(1))-run['capture']['trigger_monotonic'];rows=[];rng=np.random.default_rng(51062)
    for m in prot['marks']:
        z=matched_curve(x,prepare_template(bank[m['key']],m['device']));expected=anchor+m['time'];a=round((expected-.15)*sr);b=round((expected+.5)*sr);i=a+int(np.argmax(abs(z[a:b])))
        fake=rng.normal(size=len(bank[m['key']])).astype(np.float32);zz=matched_curve(x,prepare_template(fake,m['device']));neg=float(max(abs(zz[a:b])))
        peak=float(abs(z[i]));rows.append(dict(**m,matched_z=peak,absent_code_z=neg,delay_s=i/sr+.008-expected,present=peak>=12 and peak>=1.8*neg))
    devices={}
    for d in [0,1]:
        found=[r for r in rows if r['device']==d and r['present']];delays=[r['delay_s'] for r in found]
        devices[str(d)]=dict(markers_present=len(found),requested_markers=4,detected=len(found)>=3 and np.ptp(delays)<.005 if found else False,
            median_delay_s=float(np.median(delays)) if delays else None,delay_range_s=float(np.ptp(delays)) if delays else None)
    result=dict(rows=rows,devices=devices,raw=run['raw'],transfer_summary=run['stdout'],returncode=run['returncode'],
        frames_per_channel=len(x),channels=x.shape[1],sample_rate=sr,clip_samples_per_channel=np.sum(abs(x)>=.999,axis=0).tolist(),
        peak_dbfs_per_channel=(20*np.log10(np.max(abs(x),axis=0)+1e-30)).tolist(),
        gate='z>=12 and target/independent absent-code>=1.8; >=3/4 markers plus delay spread<5ms. Completion remains separate from acoustic success.')
    # bool(np.bool_) for portable JSON serialization.
    for v in devices.values():v['detected']=bool(v['detected'])
    dump(out/'acoustic_validation.json',result);print(json.dumps(devices),flush=True)

if __name__=='__main__':main()
