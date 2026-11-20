"""Prepare and execute individually documented physical geometry measurements.

No missing coordinates, room changes, or trajectories are silently generated.
The plan is not evidence that any planned physical movement actually happened.
"""
import argparse
import csv
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import concurrent.futures
import numpy as np
import soundfile as sf
from scipy import signal
from .common import ROOT,LEGACY,SR,dump,sha
from .localization import srp_phat,circular_error


def prepare(out):
    geometry=json.loads((ROOT/'data/physical_setup/uma16_nominal_geometry.json').read_text())
    sinks=json.loads((ROOT/'results/recovery_20261116/hardware/enumeration.json').read_text())
    dump(out/'setup_template.json',dict(room_id=None,room_dimensions_m=None,
        coordinates='Metres, right-handed room axes; array center is origin. Survey speaker acoustic centers independently of audio estimates.',
        array_rotation_to_room=None,channel_to_manufacturer_label=None,mapping_verified_by=None,
        nominal_mic_positions=geometry['mic_label_positions'],
        sources=[dict(device_index=i,usb_bus_path=s['properties']['device.bus_path'],alsa_card_at_previous_run=s['properties']['alsa.card'],
                      physical_label=None,measured_xyz_m=None,measurement_instrument=None) for i,s in enumerate(sinks)],
        spl_meter=None,calibrated_spl_db=None,
        note='Fill actual measurements. Nulls are missing data, not defaults; diagram pixels and inferred DoA are not independent truth.'))
    conditions=[]
    for room in ['room_A','room_B']:
        for distance in [.3,1.,2.]:
            for angle in range(0,360,36):
                conditions.append(dict(id=f'{room}_d{distance}_a{angle}',room_id=room,planned_distance_m=distance,
                    planned_azimuth_deg=angle,repetitions=3,actual_source_xyz_m=None,actual_room_pose_verified_by=None,
                    usb_bus_path=None,array_setup_file=None,status='awaiting_physical_measurement'))
            for direction in ['clockwise','counterclockwise']:
                conditions.append(dict(id=f'{room}_d{distance}_{direction}',room_id=room,planned_distance_m=distance,
                    motion=direction,trajectory_csv=None,trajectory_reference_source=None,status='awaiting_physical_measurement'))
    dump(out/'capture_plan.json',dict(static_conditions=60,moving_conditions=12,conditions=conditions,
        distinction='A scheduled angle/distance is not a measured angle/distance. Physical motion references require independent timestamped observations.'))
    dump(out/'measurement_template.json',dict(id=None,room_id=None,setup_file=str(out/'setup_template.json'),usb_bus_path=None,
        actual_source_xyz_m=None,measured_by=None,instrument=None,measured_at=None,motion='static'))


def validate(measurement,setup):
    for key in ['id','room_id','usb_bus_path','measured_by','instrument','measured_at']:
        if not isinstance(measurement.get(key),str) or not measurement[key].strip():raise ValueError(f'Missing actual {key}')
    if measurement.get('motion') not in ['static','moving']:raise ValueError('motion must be static or moving')
    if setup.get('room_id')!=measurement['room_id']:raise ValueError('Room and setup do not match')
    if not setup.get('mapping_verified_by'):raise ValueError('PCM channel mapping has not been verified')
    mapping=setup.get('channel_to_manufacturer_label')
    if not isinstance(mapping,list) or sorted(mapping)!=list(range(1,17)):raise ValueError('Need an independently verified 16-channel permutation')
    rotation=np.asarray(setup.get('array_rotation_to_room'),dtype=float)
    if rotation.shape!=(3,3) or not np.all(np.isfinite(rotation)) or not np.allclose(rotation.T@rotation,np.eye(3),atol=1e-4) or np.linalg.det(rotation)<.999:
        raise ValueError('Need the measured array orientation as a proper orthonormal rotation')
    position=np.asarray(measurement.get('actual_source_xyz_m'),dtype=float)
    if position.shape!=(3,) or not np.all(np.isfinite(position)) or np.linalg.norm(position)<.1:raise ValueError('Need a physically surveyed source center')
    labels={m['mic_label']:m['nominal_xyz_m'] for m in setup['nominal_mic_positions']}
    microphones=np.asarray([labels[i] for i in mapping])@rotation.T
    return microphones,position


def capture_measurement(path,out):
    measurement=json.loads(path.read_text());setup_path=Path(measurement['setup_file'])
    setup=json.loads(setup_path.read_text());positions,source=validate(measurement,setup)
    if (out/'capture.json').exists():raise ValueError('Use a new output directory to preserve the previous capture')
    spec=importlib.util.spec_from_file_location('physical_player',ROOT.parents[1]/'play_10_speakers.py')
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    sinks=mod.discover_speakers('UACDemo')
    matches=[s for s in sinks if s['properties'].get('device.bus_path')==measurement['usb_bus_path']]
    if len(matches)!=1:raise ValueError('Measured USB bus path does not identify exactly one current device')
    sink=matches[0];out.mkdir(parents=True,exist_ok=True)
    sys.path.insert(0,str(LEGACY/'src'));from motivation import hardware
    from .hardware_recheck import mixer
    hardware.ROOT=out
    saved=[dict(control=c,values=mixer(sink['properties']['alsa.card'],c)) for c in ['PCM Playback Volume','PCM Playback Switch']]
    dump(out/'input_measurement.json',measurement);dump(out/'input_setup.json',setup)
    sample_rate=48000;t=np.arange(2*sample_rate)/sample_rate
    probe=(.08*signal.chirp(t,300,2,6500,method='logarithmic')*signal.windows.tukey(len(t),.1)).astype(np.float32)
    moving=measurement['motion']=='moving'
    audio=np.zeros((24 if moving else 11)*sample_rate,np.float32)
    if moving:
        rng=np.random.default_rng(20261116)
        noise=signal.sosfilt(signal.butter(4,[300,6000],fs=sample_rate,btype='bandpass',output='sos'),rng.normal(size=20*sample_rate))
        audio[sample_rate:21*sample_rate]=noise/max(abs(noise))*.06*signal.windows.tukey(len(noise),.1)
    else:
        for at in [1,4,7]:audio[at*sample_rate:at*sample_rate+len(probe)]=probe
    stimulus=out/'sweep.wav';sf.write(stimulus,np.column_stack([audio,audio]),sample_rate,subtype='PCM_16')
    pool=concurrent.futures.ThreadPoolExecutor(1);jobs=[]
    try:
        subprocess.run(['amixer','-c',sink['properties']['alsa.card'],'sset','PCM','25%','unmute'],check=True,capture_output=True)
        def play():return subprocess.run(['aplay','-D','hw:'+sink['properties']['alsa.card']+',0',str(stimulus)],capture_output=True,text=True,timeout=35)
        raw=hardware.record('surveyed_motion' if moving else 'surveyed_sweep',28 if moving else 15,lambda:jobs.append(pool.submit(play)));played=jobs[0].result()
    finally:
        pool.shutdown(wait=True)
        restored=[dict(r,restored=mixer(sink['properties']['alsa.card'],r['control'],r['values'])==r['values']) for r in saved]
        dump(out/'mixer_restored.json',restored)
    if not all(r['restored'] for r in restored):raise RuntimeError('Mixer restoration failed')
    dump(out/'capture.json',dict(raw=str(raw),raw_sha256=sha(raw),measurement=measurement,
        geometry=positions.tolist(),source_position=source.tolist(),playback_returncode=played.returncode,
        playback_stderr=played.stderr,actual_spl_db=setup.get('calibrated_spl_db')))
    if moving:
        dump(out/'awaiting_trajectory.json',dict(status='awaiting_independent_trajectory',
            columns=['t_seconds','x_m','y_m','z_m'],required_coverage_seconds=[1,21],
            time_origin='UMA capture sample zero; align independent camera/position records to this clock',
            command='python -m aslbench.physical_measurements score --output CAPTURE_FOLDER --trajectory MEASURED.csv --reviewer NAME --reference-source CAMERA_OR_SURVEY_FILE',
            prohibition='Do not use scheduled positions, constant-speed assumptions or audio-estimated DoA as trajectory truth.'))
    else:score_capture(out)


def score_capture(out,trajectory=None,reviewer=None,reference_source=None):
    record=json.loads((out/'capture.json').read_text());x,rate=sf.read(record['raw'],dtype='float32',always_2d=True)
    if rate!=SR or x.shape[1]!=16:raise ValueError('Expected synchronous 16ch PCM')
    source=np.array(record['source_position']);positions=np.array(record['geometry'])
    prediction=srp_phat(x,positions);times=prediction['times']
    # Only the scheduled sweep interiors are scored; physical start uncertainty
    # is reported, and a failed playback does not become valid angle evidence.
    moving=record['measurement']['motion']=='moving'
    if moving:
        if not trajectory or not reviewer or not reference_source:raise ValueError('Independent trajectory, reviewer and reference source are required')
        with Path(trajectory).open() as f:rows=list(csv.DictReader(f))
        observed=np.array([[float(r[k]) for k in ['t_seconds','x_m','y_m','z_m']] for r in rows])
        if len(observed)<3 or not np.all(np.isfinite(observed)) or not np.all(np.diff(observed[:,0])>0):raise ValueError('Need finite, strictly increasing observed trajectory samples')
        if observed[0,0]>1.05 or observed[-1,0]<20.95:raise ValueError('Trajectory must cover the 1-21 second stimulus interval')
        reference_path=Path(reference_source)
        if not reference_path.exists():raise ValueError('Independent camera/survey source file does not exist')
        xyz=np.stack([np.interp(times,observed[:,0],observed[:,j]) for j in [1,2,3]],1)
        truth=np.rad2deg(np.arctan2(xyz[:,1],xyz[:,0]))%360
        distance=np.linalg.norm(xyz,axis=1);mask=(times>=1.5)&(times<20.5)
        dump(out/'trajectory_reference.json',dict(csv=str(Path(trajectory).resolve()),csv_sha256=sha(trajectory),
            reference_source=str(reference_path.resolve()),reference_sha256=sha(reference_path),reviewer=reviewer,
            observed_samples=len(rows),maximum_observed_gap_seconds=float(np.max(np.diff(observed[:,0]))),
            interpolation='Cartesian linear interpolation between independent observed positions; report sampling gaps'))
    else:
        mask=np.zeros(len(times),bool)
        for at in [1,4,7]:mask|=(times>=at+.5)&(times<at+1.5)
        truth=np.full(len(times),float(np.rad2deg(np.arctan2(source[1],source[0]))%360))
        distance=np.full(len(times),float(np.linalg.norm(source)))
    errors=circular_error(prediction['azimuth'][mask],truth[mask])
    valid=record['playback_returncode']==0 and np.max(abs(x))<.999 and np.all(np.sqrt(np.mean(x*x,0))>1e-7)
    dump(out/'result.json',dict(measurement=record['measurement'],distance_m=float(distance[mask].mean()),
        measured_azimuth_deg=truth[mask].tolist(),estimated_azimuth_degrees=prediction['azimuth'][mask].tolist(),
        angular_errors_degrees=errors.tolist(),mae=float(np.mean(errors)),recall10=float(np.mean(errors<=10)),recall20=float(np.mean(errors<=20)),
        pcm_and_playback_valid=bool(valid),independent_source_coordinates=True,independent_trajectory=moving,
        capture_validation_status='requires_probe_arrival_review',
        limits='Nominal manufacturer microphone coordinates with manually verified mapping/orientation; no auto-completion of unrecorded rooms/distances; physical probe-arrival gate still required.'))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','capture','score']);p.add_argument('--output',required=True);p.add_argument('--measurement')
    p.add_argument('--trajectory');p.add_argument('--reviewer');p.add_argument('--reference-source')
    a=p.parse_args();out=Path(a.output).resolve()
    if a.action=='prepare':prepare(out)
    elif a.action=='score':score_capture(out,a.trajectory,a.reviewer,a.reference_source)
    else:
        if not a.measurement:p.error('--measurement is required for capture')
        capture_measurement(Path(a.measurement),out)
