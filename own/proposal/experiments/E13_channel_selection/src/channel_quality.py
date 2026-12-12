"""Check the physical recorder's per-input energy and clipping without opening the device."""
import importlib.util, json, os
from study import *

capture_script=Path(__file__).with_name('capture.py')
spec=importlib.util.spec_from_file_location('replay_reader',capture_script)
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
dst=out(13);cfg=json.loads((dst/'capture_config.json').read_text())
probe=json.loads((ROOT.parents[1]/'uma16-data-gen/data/N01_2026-11-25/probe-1/probe.json').read_text())
windows=pd.read_csv(dst/'private_source_windows.csv').sort_values('start')
take=windows.iloc[np.linspace(0,len(windows)-1,12).round().astype(int)].copy();rows=[]
for episode,info in cfg['episodes'].items():
    cap=module.Capture(info);parts=[]
    for row in take.itertuples():
        center=(row.start+row.end)/2
        parts.append(cap.read(center-.125,center+.125))
    x=np.vstack(parts)
    for j,xy in enumerate(cfg['coordinates_m']):
        col=x[:,j];rows.append(dict(episode=episode,channel=j+1,x_m=xy[0],y_m=xy[1],radius_m=np.linalg.norm(xy),
                probe_relative_gain_db=probe['mic_gain_db'][j],sampled_windows=len(take),sampled_seconds=len(col)/cfg['sample_rate'],
                peak_abs=np.abs(col).max(),rms_dbfs=10*np.log10(np.mean(col**2)+1e-12),full_scale_samples=int(np.sum(np.abs(col)>=1-1/32768)),
                all_zero=not col.any(),clock_deviation_ms=info['max_clock_deviation_ms']))
csv(pd.DataFrame(rows),dst/'physical_channel_quality.csv')
dump(dict(all_chunk_files=sum(len(ep['chunks']) for ep in cfg['episodes'].values()),recordings=len(cfg['episodes']),
          sample_windows=take.id.tolist(),qc_seconds_per_channel_recording=len(take)*.25,
          geometry_source='archived ALSA/probe QC mic coordinate map',seat_angle_source='independent sweep in each occupied slot; SRP-PHAT estimated direction, no optical measurement',
          channel_1_description='fixed ch1 waveform for ECAPA; its radius is not the smallest radius on the array',gains_reference='relative to array calibration probe'),
     dst/'physical_channel_quality_protocol.json')
