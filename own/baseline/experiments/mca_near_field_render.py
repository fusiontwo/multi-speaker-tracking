"""Run the USTC JSALT near-field room renderer on original close-talk training segments."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np
import soundfile as sf
from evaluation.io import digest
from scripts.notsofar_nf_schedule import AUTHOR,ROOT,ROOM,RATE
from scripts.serial_experiments import save

OUT=Path('results/metrics/mca_near_field')
MIXER=AUTHOR/'tools/mixaudio_mtg_return_saparate_wavs.py'


def render(scene,index,round_id,src,proofs,keep):
    seed=1+round_id*100000+index
    name=f'{round_id:04d}_{index:04d}';start=time.perf_counter()
    with tempfile.TemporaryDirectory(dir='/dev/shm',prefix='native_nf_room_') as temp:
        tmp=Path(temp);mix=tmp/'mixture.wav';inputs=[]
        for uid,offset in scene['inputs']:
            r=src[uid];clip=(ROOT/'solo'/(uid+'.wav')).resolve()
            if uid not in proofs or digest(clip)!=proofs[uid]:raise ValueError('Unverified original training utterance')
            seconds=float(np.nextafter(offset/RATE,np.inf))
            if int(seconds*RATE)!=offset:raise ValueError('Native offset changed')
            inputs.append(dict(path=str(clip),speaker_id=r['speaker_id'],offset=seconds,length_in_seconds=r['length_in_seconds']))
        spec=tmp/'mixspec.json';spec.write_text(json.dumps([dict(inputs=inputs,output=str(mix))]))
        log=tmp/'native.json'
        cmd=[sys.executable,str(Path('scripts/jsalt_native_mixer.py')),'--iolist',str(spec),'--outlist',str(tmp/'output.scp'),
             '--log',str(log),'--random_seed',str(seed),'--sample_rate',str(RATE),'--cancel_dcoffset','--mixers_configfile',str(ROOM)]
        lib=(Path('.runtime')/'jsalt_nf').resolve()
        env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',LD_LIBRARY_PATH=str(lib)+':'+os.getenv('LD_LIBRARY_PATH',''),
                 PYTHONPATH=str(lib)+':'+str(AUTHOR.resolve()))
        with (tmp/'native.log').open('w') as f:
            process=subprocess.run(cmd,env=env,stdout=f,stderr=subprocess.STDOUT)
        if process.returncode:
            raise RuntimeError('Native mixer failed: '+(tmp/'native.log').read_text()[-2500:])
        native=json.loads(log.read_text())[0]
        speakers=sorted({r['speaker_id'] for r in inputs})
        names=[mix,*[tmp/f'mixture_early_image{speaker}.wav' for speaker in speakers]]
        waves={};peaks={};hashes={}
        for file in names:
            info=sf.info(file)
            if info.frames!=scene['samples'] or info.samplerate!=RATE or info.channels!=7 or info.subtype!='PCM_16':
                raise ValueError(f'Original seven-channel mixer output mismatch: {file.name} {info}')
            samples=sf.read(file,dtype='int16')[0]
            if not np.any(samples):raise ValueError('Silent native output')
            waves[file.name]=samples
            peaks[file.name]=int(np.abs(samples.astype(np.int32)).max());hashes[file.name]=digest(file)
        residue=waves['mixture.wav'].astype(float)-sum(v.astype(float) for k,v in waves.items() if k!='mixture.wav')
        normalized_residual=float(np.linalg.norm(residue)/np.linalg.norm(waves['mixture.wav'].astype(float)))
        if keep:
            import shutil
            d=OUT/'example';d.mkdir(exist_ok=True)
            for f in names+[log,tmp/'native.log']:shutil.copyfile(f,d/f.name)
        return dict(scene=name,seed=seed,inputs=scene['inputs'],samples=scene['samples'],speakers=speakers,
                    waveform_sha256=hashes,peak_pcm=peaks,early_sum_residual_norm_ratio=normalized_residual,
                    room_parameters={k:v for k,v in native.items() if k not in ('output','inputs')},wall_s=time.perf_counter()-start)


def main():
    a=argparse.ArgumentParser();a.add_argument('--all',action='store_true');args=a.parse_args()
    OUT.mkdir(parents=True,exist_ok=True);cp=OUT/'rounds';cp.mkdir(exist_ok=True)
    source=json.loads((ROOT/'catalog.json').read_text())['sources'];sources={r['utterance_id']:r for r in source}
    receipts=json.loads((ROOT/('native_audio.json' if args.all else 'first_audio.json')).read_text())['source_receipts']
    checks={};by_file={r['file']:r['sha256'] for r in source}
    for f,h in receipts.items():
        p=ROOT/'source_receipts'/(by_file[f]+'.json')
        if digest(p)!=h:raise ValueError('Changed original PCM receipt')
        checks.update(json.loads(p.read_text())['clips'])
    full=json.loads((ROOT/'schedule.json').read_text()) if args.all else None
    rounds=full['rounds'] if args.all else 1
    total=0;rooms=0
    environment=dict(geometry_sha256=digest(ROOM),mixer_sha256=digest(MIXER),compatibility_sha256=digest('scripts/jsalt_native_mixer.py'),driver_sha256=digest(__file__),
        simulator_revision=subprocess.check_output(['git','-C',str(AUTHOR),'rev-parse','HEAD'],text=True).strip(),
        rir_revision=subprocess.check_output(['git','-C','vendor/jsalt_rir_generator','rev-parse','HEAD'],text=True).strip(),
        rir_compiled_sha256=digest('.runtime/jsalt_nf/librirgen.so'),source_catalog_sha256=digest(ROOT/'catalog.json'))
    rollups={}
    for index in range(rounds):
        track=ROOT/'rounds'/f'{index:04d}.json.gz';schedules=json.loads(gzip.decompress(track.read_bytes()))
        if not args.all:schedules=schedules[:1]
        group=cp/f'{index:04d}';group.mkdir(exist_ok=True)
        for i,scene in enumerate(schedules):
            path=group/f'{i:04d}.json'
            if not path.is_file():
                result=render(scene,i,index,sources,checks,keep=(i==0 and index==0))
                save(path,dict(**result,environment=environment,schedule_sha256=digest(track)))
            result=json.loads(path.read_text())
            if result['environment']!=environment or result['schedule_sha256']!=digest(track) or result['samples']!=scene['samples']:
                raise ValueError('Changed registered simulation')
            total+=result['samples'];rooms+=1
        rollups[str(index)]=hashlib.sha256(''.join(digest(group/f'{i:04d}.json') for i in range(len(schedules))).encode()).hexdigest()
        print(index,rooms,total/(3600*RATE),'rendered hours',flush=True)
    if args.all and total!=full['samples']:raise ValueError('Incomplete native render')
    save(OUT/('rendered_all.json' if args.all else 'first_room.json'),dict(rooms=rooms,samples=total,hours=total/(3600*RATE),round_sha256=rollups,
        environment=environment,scope='Original publicly released USTC mixer, circular7 geometry and actual, strictly solo, train-only close-talk clips. Sources repeat between generated rooms. Speaker positions describe simulation. The original NF-Sim manifest and acoustic choices of Niu et al. were unavailable. The early-image sums exclude the late reverberation in the full mixture.'))


if __name__=='__main__':
    main()
