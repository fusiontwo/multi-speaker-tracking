"""Offline checks and plots. Does not play audio or modify any prior result."""
import json,hashlib
import numpy as np
import soundfile as sf
from scipy import signal
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from common import R,dump
from uma16_playback_validator import matched_curve,prepare_template

def main():
    out=R/'results/quiet_dynamic_v1';a=json.loads((out/'analysis.json').read_text());p=json.loads((out/'protocol.json').read_text());run=json.loads((out/'run.json').read_text())
    x,sr=sf.read(run['raw'],dtype='float32');bank=np.load(out/'probes.npz');positive=[r for r in a['rows'] if r['present']]
    # Synthetic positive control = sum of ten independently recorded acoustic
    # snippets, aligned to their measured starts. Clearly not physical playback.
    mix=np.zeros((24000,16),np.float32);chosen=[]
    for d in range(10):
        row=next(r for r in a['rows'] if r['case']==f'turn_r0_d{d}' and r['within']==.25)
        source_start=row['expected_raw_s']+row['timing_error_s'];offset=round((source_start-.2)*sr)
        segment=x[offset:offset+round(.7*sr)]
        mix[4800:4800+len(segment)]+=segment;chosen.append(row)
    sf.write(R/'data/synthetic_ten_quiet.wav',mix,sr,subtype='FLOAT')
    synth=[];rng=np.random.default_rng(51083)
    for row in chosen:
        t=prepare_template(bank[row['key']],row['device']);z=matched_curve(mix,t)
        left=round((.5-.008-.008)*sr);right=round((.5-.008+.008)*sr);peak=float(max(abs(z[left:right])))
        fake=rng.normal(size=len(bank[row['key']])).astype(np.float32);zz=matched_curve(mix,prepare_template(fake,row['device']));neg=float(max(abs(zz[left:right])))
        synth.append(dict(device=row['device'],z=peak,negative_z=neg,present=peak>=12 and peak>=1.8*neg))
    result=dict(samples_per_channel=len(x),channels=x.shape[1],sample_rate=sr,duration_s=len(x)/sr,
        clip_samples_per_channel=np.sum(abs(x)>=.999,axis=0).tolist(),peak_dbfs_per_channel=(20*np.log10(np.max(abs(x),axis=0)+1e-30)).tolist(),
        silent_channels=[i for i in range(16) if not np.any(x[:,i])],submitted_markers=len(a['rows']),detected_markers=len(positive),
        turn_markers_detected=sum(r['present'] for r in a['rows'] if r['case'].startswith('turn')),
        turn_markers_total=sum(r['case'].startswith('turn') for r in a['rows']),
        detection_timing_error_ms=dict(median=float(np.median([r['timing_error_s'] for r in positive])*1000),max_absolute=max(abs(r['timing_error_s'])*1000 for r in positive)),
        absent_code_max_z=max(r['absent_code_z'] for r in a['rows']),
        below_gate_target_max_z=max(r['matched_z'] for r in a['rows'] if not r['present']),
        positive_min_z=min(r['matched_z'] for r in positive),pcm_errors=[e for e in run['scheduler']['events'] if e['errors']],
        synthetic_positive_control=synth,synthetic_detected=sum(r['present'] for r in synth),
        limitation='84.2 s engineering trial, not a 30 minute speech or drift test; digital clipping is not calibrated SPL. Synthetic mixture sums recorded noises too.')
    dump(R/'results/quiet_validation_summary.json',result)
    matrix=np.full((len(p['cases']),10),np.nan)
    for i,(case,ids) in enumerate(p['cases']):
        for d in ids:matrix[i,d]=sum(r['present'] for r in a['rows'] if r['case']==case and r['device']==d)
    fig,ax=plt.subplots(figsize=(9,9));im=ax.imshow(matrix,aspect='auto',vmin=0,vmax=3,cmap='RdYlGn');ax.set_xticks(range(10));ax.set_yticks(range(len(p['cases'])),[c for c,_ in p['cases']]);ax.set_xlabel('USB-path device index (not measured physical angle)');ax.set_title('Quiet dynamic playback: detected markers / 3');fig.colorbar(im,ax=ax,label='Detected marker count');fig.tight_layout();fig.savefig(R/'plots/quiet_dynamic_detection.png',dpi=160);plt.close(fig)
    life=json.loads((R/'results/quiet_lifecycle_v1/analysis.json').read_text())['rows'];fig,ax=plt.subplots(figsize=(8,4))
    for name in dict.fromkeys(r['condition'] for r in life):
        rr=[r for r in life if r['condition']==name];ax.plot([r['within'] for r in rr],[r['z'] for r in rr],marker='o',label=name)
    ax.set_xlabel('Probe position in audible payload (s)');ax.set_ylabel('Matched score (diagnostic)');ax.set_title('Device 0: active silent preroll recovers early probes');ax.legend(fontsize=8);fig.tight_layout();fig.savefig(R/'plots/startup_interventions.png',dpi=160);plt.close(fig)
    print(json.dumps(result),flush=True)

if __name__=='__main__':main()
