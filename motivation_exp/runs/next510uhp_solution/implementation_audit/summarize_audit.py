"""Preserve audit evidence, negative controls and detector sensitivity limits."""
import csv,hashlib,json,subprocess
from pathlib import Path
import numpy as np
import soundfile as sf
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from independent_sequence_analysis import detect

ROOT=Path(__file__).resolve().parent
run=ROOT/'stock_run_v3'
a=json.loads((run/'sequence_analysis.json').read_text())
cal=[r for r in a['rows'] if r['label'].startswith('solo_')]
noise_limit=max(r['maximum_decoy_score'] for r in cal)
gate=1.5*noise_limit
# Gate is calibrated on individual-output controls, not chosen to accept each
# pair result. The weak swapped-code case remains explicitly inconclusive.
classifications=[]
for r in a['rows']:
    classifications.append(dict(label=r['label'],above_control_gate=[k for k,v in r['targets'].items() if v['score']>gate],
        gate=gate,scores={k:v['score'] for k,v in r['targets'].items()},max_decoy=r['maximum_decoy_score'],
        note='Below-gate is absence of sufficiently strong evidence, not proof of literal acoustic silence.'))
(ROOT/'control_calibrated_results.json').write_text(json.dumps(dict(calibration_max_decoy=noise_limit,gate=gate,
    multiplier=1.5,statistical_false_alarm_probability='not calibrated',rows=classifications),indent=2))

bank=np.load(run/'probes.npz')
solo,sr=sf.read(run/'solo_1_B/raw.wav',dtype='float32')
negative,_=sf.read(run/'silent_0_active_1/raw.wav',dtype='float32')
rows=[]
for gain in [1,.5,.25,.1,0]:
    y=negative.copy()
    # Add measured acoustic snippets, not a dry waveform. These snippets include
    # their original background; this is a sensitivity control, never playback.
    for k in range(3):
        i=round((3.18+k)*sr);j=round((3.38+k)*sr);n=round(.5*sr)
        y[j:j+n]+=gain*solo[i:i+n]
    result=detect(y,[bank[f'B{k}'] for k in range(3)],sr)
    rows.append(dict(injected_recording_gain=gain,**result,above_control_gate=result['score']>gate))
    if gain==1:sf.write(ROOT/'synthetic_missing_B_positive_control.wav',y,sr,subtype='FLOAT')
(ROOT/'synthetic_injection_sensitivity.json').write_text(json.dumps(dict(rows=rows,
    synthetic=True,limitation='Recorded snippets include background. This does not measure a physical output attenuation limit or prove cabinet silence.'),indent=2))

labels=['solo_0_A','solo_1_B','same_01_AB','same_10_BA','same_01_BA','different_04_AB','silent_0_active_1']
chosen=[next(r for r in a['rows'] if r['label']==label) for label in labels]
pos=np.arange(len(chosen));fig,ax=plt.subplots(figsize=(10,4))
for i,key in enumerate(['A','B']):ax.bar(pos+(i-.5)*.3,[r['targets'][key]['score'] for r in chosen],.3,label=f'Code {key}')
ax.plot(pos,[r['maximum_decoy_score'] for r in chosen],'kx',label='Maximum absent-code control')
ax.axhline(gate,color='gray',linestyle='--',label='Individual-control gate (diagnostic)')
ax.set_xticks(pos,labels,rotation=22,ha='right');ax.set_ylabel('Full-sequence NCC score');ax.legend(fontsize=8)
ax.set_title('Stock aplay + arecord; low volume, no spatial template')
fig.tight_layout();fig.savefig(ROOT/'independent_control_results.png',dpi=170);plt.close(fig)

manifest=[]
for p in sorted(ROOT.glob('stock_run_v*/*/raw.wav')):
    info=sf.info(p)
    x,_=sf.read(p,dtype='float32')
    manifest.append(dict(path=str(p.resolve()),frames_per_channel=info.frames,channels=info.channels,
        sample_rate=info.samplerate,duration_s=info.duration,
        muted_channels=np.flatnonzero(np.max(abs(x),axis=0)==0).tolist(),
        clipping_samples=int(np.sum(abs(x)>=.999)),sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
(ROOT/'capture_manifest.json').write_text(json.dumps(manifest,indent=2))

old=json.loads((ROOT.parent.parent/'longform_10speaker_array/results/usb_packet_analysis.json').read_text())
new=json.loads((ROOT/'usb_packet_revalidated.json').read_text())
same=all(x==y for x,y in zip(old['devices'],new['devices']))
(ROOT/'trace_comparison.json').write_text(json.dumps(dict(all_device_statistics_unchanged=same,
    devices=len(new['devices']),sampled_payloads=sum(d['sampled_payloads'] for d in new['devices']),
    matched_sampled_payloads=sum(d['exact_expected_file_matches'] for d in new['devices']),
    no_full_payload_reconstruction=True),indent=2))
final={str(p):p.read_text() for p in Path('/proc/asound').glob('card*/pcm*/sub*/status') if not p.read_text().startswith('closed')}
(ROOT/'final_pcm_state.json').write_text(json.dumps(dict(active=final,
    uma_capture_controls=subprocess.check_output(['amixer','-c','4','contents'],text=True)),indent=2))
print(json.dumps(dict(capture_count=len(manifest),capture_seconds=sum(m['duration_s'] for m in manifest),
    gate=gate,classifications=classifications,injections=rows,trace_statistics_unchanged=same),indent=2))
