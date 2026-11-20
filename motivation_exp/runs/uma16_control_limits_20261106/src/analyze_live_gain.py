"""Analyze saved UMA capture; never opens hardware or changes controls.

RMS attenuation includes ambient microphone noise, not just the quiet probe.
Cross-channel normalization removes common room-level changes for per-channel
tests. Master tests have no untouched channel and retain that limitation.
"""
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
from scipy import ndimage, signal

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/live_gain'
protocol = json.loads((OUT / 'protocol.json').read_text())
run = json.loads((OUT / 'run.json').read_text())
integer, fs = sf.read(OUT / 'raw.wav', dtype='int32', always_2d=True)
x = integer.astype(np.float64) / 2**31
epoch_offset = run['epoch_monotonic'] - run['capture_trigger_monotonic']
filtered = signal.sosfiltfilt(signal.butter(4, [700, 4500], fs=fs,
                                         btype='bandpass', output='sos'), x, axis=0)

def interval(start, end):
    return slice(round((start + epoch_offset) * fs), round((end + epoch_offset) * fs))

baseline = np.sqrt(np.mean(filtered[interval(3.15, 5.95)]**2, axis=0))
rows = []
for spec in protocol['specs']:
    sl = interval(spec['time'] + .15, spec['time'] + spec['duration'] - .05)
    y = filtered[sl]
    rms = np.sqrt(np.mean(y*y, axis=0))
    # Null denotes digital silence; do not report an arbitrary -240 dB floor.
    db = np.full(16, np.nan)
    nonzero = np.any(integer[sl] != 0, axis=0)
    db[nonzero] = 20*np.log10(rms[nonzero]/baseline[nonzero])
    expected = np.array(spec['vol']) - 127 + spec['master'] - 127
    muted = np.array([v == 'off' for v in spec['switches']]) | (not spec['master_on'])
    unaffected = (expected == 0) & ~muted
    correction = float(np.median(db[unaffected])) if np.any(unaffected) else None
    normalized = db-correction if correction is not None else None
    def finite(values):
        return [float(v) if np.isfinite(v) else None for v in values]
    rows.append(dict(name=spec['name'],start_s=spec['time'],duration_s=spec['duration'],
        requested_db=expected.tolist(),muted=muted.tolist(),rms_db_relative_to_initial_baseline=finite(db),
        unchanged_channel_common_offset_db=correction,
        relative_db_after_unchanged_channel_normalization=None if normalized is None else finite(normalized),
        zero_fraction_per_channel=np.mean(integer[sl] == 0,axis=0).tolist(),
        raw_ch1_min=int(integer[sl,0].min()),raw_ch1_max=int(integer[sl,0].max())))

group_rows = [row for row in rows if row['name'].startswith('group_')]
matrix = np.array([row['relative_db_after_unchanged_channel_normalization'] for row in group_rows])
requested_matrix = np.array([row['requested_db'] for row in group_rows])
target_error = (matrix-requested_matrix)[requested_matrix == -12]
untouched = matrix[requested_matrix == 0]

# Verify each 100 ms gain state well away from changes; exact wire latency is
# not identifiable from these ALSA trigger timestamps and smoothed energies.
fast = []
ref_ratio = baseline[0]**2 / np.median(baseline[1:]**2)
for e in run['events']:
    if e['name'] != 'fast_gain':
        continue
    relative = e['start'] - run['capture_trigger_monotonic']
    sl = slice(round((relative+.025)*fs),round((relative+.075)*fs))
    p = np.mean(filtered[sl]**2,axis=0)
    measured = float(10*np.log10(p[0]/np.median(p[1:])/ref_ratio))
    wanted = -24 if e['step']%2 == 0 else 0
    fast.append(dict(step=e['step'],requested_db=wanted,measured_relative_db=measured,
        within_3db=abs(measured-wanted)<=3,
        call_and_readback_ms=(e['end']-e['start'])*1000,
        scheduled_start_error_ms=(e['start']-run['epoch_monotonic']-e['target'])*1000))

summary = dict(
    method='700-4500 Hz zero-phase bandpass RMS; 150 ms guard after each change; no host recording gain or resampling',
    limitations=['RMS includes ambient sound and microphone noise; not isolated probe transfer gain.',
        'Master gain comparison has no simultaneous unchanged-channel reference.',
        'No sound-level calibrator: absolute SPL, sensitivity, sensor noise and ENOB not measured.',
        'ALSA trigger time plus PCM index is insufficient for calibrated sub-ms control latency.',
        'Short capture does not validate 30-minute stability or a maximum control update rate.'],
    sample_rate=fs,channels=integer.shape[1],frames_per_channel=len(integer),
    expected_frames=1008000,duration_seconds=len(integer)/fs,
    capture_returncode=run['capture_returncode'],playback_returncode=run['playback_returncode'],
    clipping_samples_per_channel=np.sum(np.abs(x)>=.999,axis=0).tolist(),
    peak_dbfs_per_channel=(20*np.log10(np.max(np.abs(x),axis=0))).tolist(),
    logged_xrun_or_overrun=bool(__import__('re').search(r'(overrun|underrun|xrun|error)',(OUT/'arecord.log').read_text(),__import__('re').I)),
    frame_continuity_scope='Expected frame count, no ALSA error, all monitored states RUNNING; no independent hardware sample counter available.',
    all_monitor_states_running=all('state: RUNNING' in v['capture'] for v in run['monitor']),
    per_channel_minus12_max_abs_error_db=float(np.max(np.abs(target_error))),
    unchanged_channels_max_abs_change_db=float(np.max(np.abs(untouched))),
    fast_gain=dict(command_rate_hz=10,commands=len(fast),states_within_3db=sum(v['within_3db'] for v in fast),
        max_abs_error_db=max(abs(v['measured_relative_db']-v['requested_db']) for v in fast),
        median_call_and_readback_ms=float(np.median([v['call_and_readback_ms'] for v in fast])),
        p95_call_and_readback_ms=float(np.percentile([v['call_and_readback_ms'] for v in fast],95)),
        calibrated_hardware_settling_latency_ms=None),
    deep_attenuation='At -127 dB, channel 1 contains only -8 and 0 as int32; observed attenuation reaches quantization floor, not a measured 127 dB acoustic dynamic range.',
    states=rows,fast_states=fast)
(OUT/'analysis.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
with (OUT/'gain_measurements.csv').open('w') as file:
    writer=csv.writer(file)
    writer.writerow(['state','channel_1based','requested_db','muted','measured_db_vs_baseline','relative_db_normalized','zero_fraction'])
    for row in rows:
        for i in range(16):
            normalized=row['relative_db_after_unchanged_channel_normalization']
            writer.writerow([row['name'],i+1,row['requested_db'][i],row['muted'][i],row['rms_db_relative_to_initial_baseline'][i],
                normalized[i] if normalized is not None else None,row['zero_fraction_per_channel'][i]])

fig,axes=plt.subplots(1,2,figsize=(11,4))
ch=[r for r in rows if r['name'].startswith('ch1_') and r['name'].endswith('dB')]
axes[0].plot([r['requested_db'][0] for r in ch],[r['relative_db_after_unchanged_channel_normalization'][0] for r in ch],'o-',label='Channel 1')
master=[r for r in rows if r['name'].startswith('master_') and r['name'].endswith('dB')]
axes[0].plot([r['requested_db'][0] for r in master],[np.median(r['rms_db_relative_to_initial_baseline']) for r in master],'s-',label='Master: median 16 channels')
axes[0].plot([-127,0],[-127,0],'k--',label='Requested attenuation')
axes[0].set(xlabel='Requested gain (dB)',ylabel='Measured band RMS change (dB)',title='Gain response; deep settings reach PCM floor')
axes[0].grid(alpha=.3);axes[0].legend(fontsize=8)
im=axes[1].imshow(matrix,vmin=-12,vmax=5,aspect='auto',cmap='coolwarm')
axes[1].set(xticks=range(16),xticklabels=range(1,17),yticks=range(4),yticklabels=range(4),xlabel='Microphone channel',ylabel='Gain group',title='16-channel gain test; channel 8 impulses retained')
for group in [0,1]:
    axes[1].text(7,group,f'+{matrix[group,7]:.1f}',ha='center',va='center',fontsize=7)
fig.colorbar(im,ax=axes[1],label='Normalized RMS change (dB)')
fig.tight_layout();fig.savefig(ROOT/'plots/gain_and_channels.png',dpi=180);plt.close(fig)

power=ndimage.uniform_filter1d(filtered**2,80,axis=0)
ratio=10*np.log10(np.maximum(power[:,0],1e-30)/np.maximum(np.median(power[:,1:],axis=1),1e-30)/ref_ratio)
t=np.arange(len(x))/fs-epoch_offset
sel=(t>=55)&(t<56)
fig,ax=plt.subplots(figsize=(10,3.5));ax.plot(t[sel],ratio[sel],lw=.7,label='PCM energy ratio (centered 5 ms)')
ax.step([55+v['step']*.1 for v in fast[:11]],[-24 if v['step']%2==0 else 0 for v in fast[:11]],where='post',ls='--',label='Requested')
ax.set(xlabel='Seconds since playback launch',ylabel='Channel 1 relative gain (dB)',ylim=(-30,6),title='10 Hz control during uninterrupted 16-channel capture')
ax.legend();ax.grid(alpha=.3);fig.tight_layout();fig.savefig(ROOT/'plots/live_gain_10hz.png',dpi=180);plt.close(fig)
print(json.dumps({k:v for k,v in summary.items() if k not in ['states','fast_states']},indent=2))
