"""Read-only, measured-coordinate LOCATA adapter; no inferred synchronization."""
from pathlib import Path
import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import resample_poly


def table(path):
    return pd.read_csv(path, sep='\t')


def seconds(frame):
    return frame.hour.to_numpy(float)*3600 + frame.minute.to_numpy(float)*60 + frame.second.to_numpy(float)


def source_coordinates(source, microphones):
    """Paper Eq6-10: azimuth from +x, signed elevation from horizontal."""
    delta = np.asarray(source) - np.asarray(microphones).mean(0)
    return dict(azimuth_degrees=float(np.degrees(np.arctan2(delta[1], delta[0])) % 360),
        elevation_degrees=float(np.degrees(np.arctan2(delta[2], np.hypot(delta[0], delta[1])))),
        zenith_degrees=float(np.degrees(np.arctan2(np.hypot(delta[0], delta[1]), delta[2]))),
        distance_m=float(np.linalg.norm(delta)))


def angular_error(prediction, target):
    return np.abs((np.asarray(prediction) - np.asarray(target) + 180) % 360 - 180)


def load_recording(folder, channels, *, track_array_pose=False):
    folder = Path(folder)
    audio, sr = sf.read(folder/'audio_array_benchmark2.wav', always_2d=True, dtype='float64')
    if sr != 48000 or audio.shape[1] != 12: raise ValueError('Unexpected LOCATA NAO header')
    if len(channels) != len(set(channels)) or any(c < 0 or c >= 12 for c in channels):
        raise ValueError('Invalid ordered channel subset')
    timestamps = table(folder/'audio_array_timestamps_benchmark2.txt')
    times = seconds(timestamps)
    if len(times) != len(audio): raise ValueError('Audio/timestamp length mismatch')
    residual = times - times[0] - np.arange(len(times)) / sr
    if np.max(np.abs(residual)) > 1e-6: raise ValueError('Nonuniform audio timestamps; no correction invented')
    if timestamps[['year','month','day']].drop_duplicates().shape[0] != 1:
        raise ValueError('Midnight crossing requires explicit absolute time support')
    array = table(folder/'position_array_benchmark2.txt')
    mic_columns = [f'mic{c+1}_{axis}' for c in channels for axis in 'xyz']
    mic_all = array[mic_columns].to_numpy(float).reshape(len(array), len(channels), 3)
    if not track_array_pose and np.max(np.abs(mic_all - mic_all[0])) > 1e-9:
        raise ValueError('Static task has moving array; require per-frame measured geometry')
    xyz = mic_all[0]
    sources = []
    nframes = len(audio) // 12000
    frame_times = times[0] + (np.arange(nframes)+.5)*.25
    if track_array_pose:
        pose_time = seconds(array)
        if frame_times[0] < pose_time[0] or frame_times[-1] > pose_time[-1] or np.any(np.diff(pose_time)<0):
            raise ValueError('Invalid measured array pose clock')
        # OptiTrack can repeat a quantized timestamp. Average simultaneous samples.
        pose_time, start, counts = np.unique(pose_time,return_index=True,return_counts=True)
        mic_pose = np.add.reduceat(mic_all,start,axis=0) / counts[:,None,None]
        interpolated = np.stack([np.interp(frame_times, pose_time, c) for c in mic_pose.reshape(len(pose_time),-1).T],axis=1)
        measured = interpolated.reshape(nframes,len(channels),3)
        centers = measured.mean(axis=1)
        centered = measured-centers[:,None,:]
        # Per-window rigid rotation from measured world pose to the first array pose.
        u, _, vh = np.linalg.svd(centered.transpose(0,2,1) @ (xyz-xyz.mean(0)))
        u[:,:,-1] *= np.linalg.det(u @ vh)[:,None]
        rotation = u @ vh
        rigid_error = float(np.max(np.linalg.norm(centered @ rotation - (xyz-xyz.mean(0)),axis=-1)))
        if not np.isfinite(rigid_error) or rigid_error > .002:
            raise ValueError('Cannot register measured array as a rigid body within 2 mm')
    for path in sorted(folder.glob('position_source_*.txt')):
        name = path.stem.removeprefix('position_source_')
        position = table(path); position_times = seconds(position)
        if frame_times[0] < position_times[0] or frame_times[-1] > position_times[-1]:
            raise ValueError('GT position extrapolation prohibited')
        vad = table(folder/f'VAD_benchmark2_{name}.txt').iloc[:,0].to_numpy()
        if len(vad) != len(audio) or not np.isin(vad, [0,1]).all(): raise ValueError('Invalid array VAD')
        fractions = vad[:nframes*12000].reshape(nframes,12000).mean(1)
        coordinates = np.stack([np.interp(frame_times,position_times,position[axis]) for axis in 'xyz'],axis=1)
        if track_array_pose:
            coordinates = np.einsum('ni,nij->nj', coordinates-centers, rotation) + xyz.mean(0)
        sources.append(dict(speaker=name, activity_fraction=fractions,
            positions=[source_coordinates(p, xyz) for p in coordinates]))
    if not sources: raise ValueError('Missing original source labels')
    resampled = resample_poly(audio[:,channels],1,3,axis=0,window=('kaiser',5.0),padtype='constant').astype('float32')
    windows = resampled[:nframes*4000].reshape(nframes,4000,len(channels))
    records = [dict(frame=i,start=i*.25,end=(i+1)*.25,duration=.25,
        original_start_sample=i*12000,original_end_sample=(i+1)*12000,
        sources=[dict(speaker=s['speaker'],activity_fraction=float(s['activity_fraction'][i]),
            **s['positions'][i]) for s in sources]) for i in range(nframes)]
    meta = dict(native_sample_rate=sr,native_channels=12,native_samples=len(audio),
        duration=len(audio)/sr,complete_frames=nframes,unscored_tail_seconds=len(audio)/sr-nframes*.25,
        audio_timestamp_max_residual_seconds=float(np.abs(residual).max()),
        geometry_global_m=xyz.tolist(),source_count=len(sources),channels=channels,
        source='https://zenodo.org/records/3630471',position_frame='global ENU; azimuth +x counterclockwise',
        VAD='official array-specific labels, not dry-source VAD')
    if track_array_pose:
        meta.update(position_frame='First measured array pose; azimuth +x counterclockwise',
                    max_rigid_registration_error_m=rigid_error, center_range_m=np.ptp(centers,axis=0).tolist())
    return windows, xyz, records, meta
