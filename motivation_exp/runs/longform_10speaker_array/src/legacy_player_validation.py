"""Acoustically test the user's ORIGINAL, unmodified play_10_speakers.py."""
import argparse
import concurrent.futures as cf
import hashlib
import json
import subprocess
import time

import numpy as np
import soundfile as sf

from hardware_validation import B,R,discover,dump,hw,peak
from usb_stream_isolation_test import tone_measure


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--normalize',action='store_true')
    a=parser.parse_args()
    label='legacy_normalized' if a.normalize else 'legacy_exact'
    out=R/'results'/label
    if out.exists():
        raise RuntimeError('Refusing to overwrite previous experiment')
    out.mkdir()
    script=B.parent/'play_10_speakers.py'
    files=R/'results/usb_stream_isolation'
    command=['python3',str(script),'--audio-dir',str(files),'--speaker-volume','100','--volume','100']
    if a.normalize:command.append('--normalize')
    sinks=discover()
    assert len(sinks)==10
    dump(out/'protocol.json',dict(command=command,script_sha256=hashlib.sha256(script.read_bytes()).hexdigest(),devices=sinks,
                                 source='Existing 25 s ten-stream time-isolated and overlapping probes',normalize=a.normalize))
    # Normalization can take longer than capture: precompute copies through the
    # ORIGINAL script's own routine, then feed those files to the original CLI.
    # Preserve the normalized files and make the invocation explicit.
    if a.normalize:
        import importlib.util
        spec=importlib.util.spec_from_file_location('legacy',script)
        mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
        chosen=mod.select_files(files,None)
        (out/'normalized').mkdir()
        prepared=mod.normalize_files(chosen,str(out/'normalized'))
        command=[x for x in command if x!='--normalize']+['--files']+[str(v[0]) for v in prepared]
        dump(out/'normalization.json',dict(method='Original normalize_files function; originals preserved',command=command,files=[str(v[0]) for v in prepared]))
    pool=cf.ThreadPoolExecutor(1);jobs=[]
    def play():
        start=time.perf_counter()
        p=subprocess.run(command,capture_output=True,text=True,timeout=40)
        return dict(start=start,elapsed=time.perf_counter()-start,returncode=p.returncode,stdout=p.stdout,stderr=p.stderr,command=command)
    def begin():jobs.append(pool.submit(play))
    try:
        raw=hw.record(label,30,begin)
        timing=jobs[0].result()
    finally:pool.shutdown(wait=True)
    dump(out/'run.json',dict(raw=str(raw),timing=timing))
    x,sr=sf.read(raw,dtype='float32',always_2d=True)
    cfg=np.load(R/'data/calibration/templates.npz');rows=[]
    for d in range(10):
        t=2+1.2*d
        # CLI setup is explicitly included in this broad search. Full-record
        # correlation is separately available to check timing false negatives.
        code=peak(x,cfg['probes'][d],t)
        tones=[tone_measure(x,sr,float(cfg['frequencies'][d]+71*k),t+.4+.3*k) for k in range(2)]
        old=json.loads((R/f'results/hardware/isolated_{d:02}.json').read_text())['rows'][d]
        relative=[float(10*np.log10((q['power']+1e-30)/(old['tones'][k]['power']+1e-30))) for k,q in enumerate(tones)]
        overlap=[peak(x,cfg['probes'][d],t) for t in [16,19,22]]
        rows.append(dict(device=d,slot_code=code,slot_tones=tones,tone_relative_db=relative,slot_code_present=code['ncc']>.15,
                         slot_tone_present=bool(all(q['snr_db']>10 for q in tones) and min(relative)>-20),overlap=overlap))
    dump(out/'result.json',dict(raw=str(raw),rows=rows))
    print(label,[(r['device'],round(r['slot_code']['ncc'],3),r['slot_tone_present']) for r in rows],flush=True)


if __name__=='__main__':main()
