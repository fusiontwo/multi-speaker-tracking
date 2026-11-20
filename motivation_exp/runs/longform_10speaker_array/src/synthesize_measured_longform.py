"""35-minute measured-response simulation from contaminated natural-meeting pseudo-stems.
This output is never classified as a simultaneous physical ten-speaker recording.
"""
import contextlib,hashlib,json,time
from pathlib import Path
import numpy as np
import soundfile as sf
from scipy import fft
R=Path(__file__).resolve().parents[1];B=R.parents[1];D=B/'datasets/longform_10speaker'
out=R/'data/measured_synthetic10';out.mkdir(exist_ok=True);t0=time.perf_counter()
source=json.loads((D/'scene.json').read_text());mapping=json.loads((D/'speaker_mapping.json').read_text())
h=np.load(R/'data/measured_transfer.npz')['impulse_responses'];length=h.shape[1];block=65536;nfft=fft.next_fast_len(block+length-1)
H=fft.rfft(h,n=nfft,axis=1).transpose(1,0,2);gains=[]
for row in mapping:
    # Same rule for all speakers; no selection by downstream recognition performance.
    gains.append(min(.025/(row['rms']+1e-12),.2/(row['peak']+1e-12)))
raw=out/'synthetic_measured_raw.wav';n=round(source['duration']*16000);peak=0.;tail=np.zeros((length-1,16),np.float32)
with contextlib.ExitStack() as stack:
    files=[stack.enter_context(sf.SoundFile(row['audio'])) for row in mapping]
    writer=stack.enter_context(sf.SoundFile(raw,'w',samplerate=16000,channels=16,subtype='FLOAT'))
    for start in range(0,n,block):
        count=min(block,n-start);x=np.stack([f.read(count,dtype='float32') for f in files],axis=1)*np.array(gains,dtype='float32')
        X=fft.rfft(x,n=nfft,axis=0);Y=np.einsum('fs,fsc->fc',X,H,optimize=True);y=fft.irfft(Y,n=nfft,axis=0)[:count+length-1]
        y[:length-1]+=tail;tail=y[count:count+length-1].copy();z=y[:count];writer.write(z);peak=max(peak,float(abs(z).max()))
        if start//block%100==0:print('SYNTH',round(start/16000,1),flush=True)
gain=.2/max(peak,1e-12);audio=out/'synthetic_measured_normalized.wav'
with sf.SoundFile(raw) as f,sf.SoundFile(audio,'w',samplerate=16000,channels=16,subtype='PCM_16') as w:
    for x in f.blocks(blocksize=65536,dtype='float32',always_2d=True):w.write(x*gain)
scene=dict(source);scene.update(id='Buw001_35min_measured_synthetic10',audio=str(audio),level='measured_response_simulation',scenario_type='synthetic',source_quality='8 leaky headsets + 2 gated farfield pseudo-stems; no clean ten-source truth',
    measured_ir=str(R/'data/measured_transfer.npz'),source_gains=gains,post_mix_gain=gain,raw_audio=str(raw),physical_recording=False)
for key in ['segments','diar_reference','boundary_segments']:
    scene[key]=[dict(u,start=min(source['duration'],u['start']+.008),end=min(source['duration'],u['end']+.008)) for u in source[key]]
(out/'scene.json').write_text(json.dumps(scene,indent=2));(R/'data/synthetic_scenes.json').write_text(json.dumps([scene],indent=2))
metadata=dict(duration_seconds=source['duration'],channels=16,sample_rate=16000,physical_simultaneous_recording=False,source_stems_clean=False,
    raw_peak=peak,postmix_gain=gain,seconds=time.perf_counter()-t0,source_gains=gains,source_mapping=mapping,
    ir_sha256=hashlib.sha256((R/'data/measured_transfer.npz').read_bytes()).hexdigest(),
    limitations=['Pseudo-source leakage is convolved again; no claim of ten clean ground-truth speakers.',
                'Short bandlimited transfer estimate, not a full-band long RIR.','No simulated clock drift or new ambient noise.',
                'All single-device transfer measurements were sequential, at earlier playback mixer level.',
                'Fixed nominal identity-to-USB-index mapping; angles only conditionally estimated.'])
(out/'metadata.json').write_text(json.dumps(metadata,indent=2));print('SYNTH_COMPLETE',metadata['seconds'],flush=True)
