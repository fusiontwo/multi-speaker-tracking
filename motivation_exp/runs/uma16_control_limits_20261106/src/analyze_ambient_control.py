"""Save the static/no-speaker contrast and isolated impulse evidence."""
import json
from pathlib import Path
import numpy as np
import soundfile as sf
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root=Path(__file__).resolve().parents[1]
p=root/'results/ambient_control'
x,fs=sf.read(p/'raw.wav',always_2d=True)
run=json.loads((p/'run.json').read_text())
# An intentionally conservative descriptive screen, not a fault classifier.
other=np.max(np.abs(x[:,[i for i in range(16) if i!=7]]),axis=1)
mask=(np.abs(x[:,7])>.003)&(np.abs(x[:,7])>10*other)
i=np.flatnonzero(mask)
groups=np.split(i,np.where(np.diff(i)>fs*.01)[0]+1) if len(i) else []
events=[]
for g in groups:
    j=int(g[np.argmax(np.abs(x[g,7]))]);t=j/fs
    nearest=min(abs(t-(e['start']-run['capture_trigger_monotonic'])) for e in run['events'])
    events.append(dict(sample=j,time_s=t,channel8_peak=float(x[j,7]),other_channels_peak=float(other[j]),
        phase='static_no_changes' if t<22 else 'channel1_10Hz_changes',nearest_change_s=nearest))
out=dict(frames=len(x),sample_rate=fs,channels=x.shape[1],capture_returncode=run['capture_returncode'],
    gain_commands=len(run['events']),clipping_count=int(np.sum(np.abs(x)>=.999)),
    isolated_channel8_events=events,
    screening_rule='abs(ch8)>0.003 FS and >10 times every other channel at same sample; hits within 10 ms grouped',
    interpretation='Isolated channel-8 impulses also occur without gain commands or speaker output. Cause is not established. No samples removed.',
    peak_dbfs_per_channel=(20*np.log10(np.max(np.abs(x),axis=0))).tolist())
(p/'isolated_impulse_analysis.json').write_text(json.dumps(out,indent=2))
static=[e for e in events if e['phase']=='static_no_changes']
if static:
    j=static[0]['sample'];a=j-80;b=j+81
    fig,ax=plt.subplots(figsize=(9,3.5));t=(np.arange(a,b)-j)/fs*1000
    for c in range(16):
        ax.plot(t,x[a:b,c],color='tab:red' if c==7 else 'gray',alpha=1 if c==7 else .4,
                label='Channel 8' if c==7 else ('Other 15 channels' if c==0 else None))
    ax.set(xlabel='Time relative to impulse peak (ms)',ylabel='PCM amplitude (FS)',
        title=f'Impulse at {j/fs:.3f} s during static gain / no speaker playback')
    ax.legend();fig.tight_layout();fig.savefig(root/'plots/channel8_static_impulse.png',dpi=180);plt.close(fig)
print(json.dumps(out,indent=2))
