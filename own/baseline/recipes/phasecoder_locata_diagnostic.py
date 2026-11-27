"""Compare fresh LOCATA logits against unambiguous single-speaker active frame centers."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import soundfile as sf

parser=argparse.ArgumentParser()
parser.add_argument('run',type=Path)
parser.add_argument('--pilot',action='store_true')
parser.add_argument('--appendix-grid',action='store_true')
parser.add_argument('--microphone-centroid',action='store_true',
                    help='Use the tracked centroid of active microphones 1–8 per paper Appendix B.')
parser.add_argument('--recorded-clock',action='store_true',
                    help='Read the dataset timestamps for each analyzed sample center.')
parser.add_argument('--task3-recording',action='store_true')
parser.add_argument('--data',type=Path)
parser.add_argument('--source-activity',action='store_true',help='Compare the clean playback VAD clock with the canonical array labels.')
parser.add_argument('--challenge-vad-dir', type=Path,
                    help='Use LOCATA organizer VAD at the nearest tracking frame for a controlled comparison.')
parser.add_argument('--frame-export',type=Path,help='Save window-level angles and eligibility for external scorer verification.')
parser.add_argument('--all-source-angles',action='store_true',help='Include every labeled direction and source mask in a separate frame export.')
args=parser.parse_args()
if args.all_source_angles and not args.frame_export:
    parser.error('--all-source-angles requires --frame-export')
if args.source_activity and (args.challenge_vad_dir or args.task3_recording):
    parser.error('--source-activity uses the static source signal clock at the audio centers')
root=(Path(__file__).resolve().parents[1]/'.artifacts').resolve()
data=args.data or root/'data/locata'
rows=json.loads((args.run/'recordings.json').read_text())
assert len(rows)==(1 if args.pilot or args.task3_recording else 31)
bins=np.linspace(-180,180,37) if args.appendix_grid else np.linspace(0,360,37,endpoint=False)
report=[]
frame_arrays={}
def time_of_day(row):
    return row['hour']*3600+row['minute']*60+row['second']
def read_pose(file):
    return np.genfromtxt(file,names=True)
def xyz(table):
    return np.stack([table[k] for k in ('x','y','z')],axis=-1)
for row in rows:
    src=data/row['source']
    d=src.parent
    probs_file=args.run/row['output']
    assert hashlib.sha256(probs_file.read_bytes()).hexdigest()==row['sha256']
    probs=np.load(probs_file)['azimuth']
    pred=probs.argmax(axis=1)
    info=sf.info(src)
    cen=(np.arange(len(pred))+.5)*.25
    sample=np.rint(cen*info.samplerate).astype(int)
    t0=np.genfromtxt(d/'audio_array_timestamps_benchmark2.txt',names=True,max_rows=1)
    req=read_pose(d/'required_time.txt')
    t_req=time_of_day(req)
    t_array=time_of_day(t0)+cen
    nominal=t_array
    if args.task3_recording or args.recorded_clock:
        wanted=set(sample.tolist())
        with (d/'audio_array_timestamps_benchmark2.txt').open() as stream:
            fields=next(stream).split()
            columns=[fields.index(key) for key in ('hour','minute','second')]
            clocks=[]
            for i,line in enumerate(stream):
                if i in wanted:
                    parts=line.split()
                    h,m,s=(float(parts[col]) for col in columns)
                    clocks.append(3600*h+60*m+s)
        assert len(clocks)==len(cen) and np.all(np.diff(clocks)>0)
        t_array=np.array(clocks)
    ix=np.clip(np.searchsorted(t_req,t_array),1,len(t_req)-1)
    ix-=np.abs(t_array-t_req[ix-1])<np.abs(t_req[ix]-t_array)
    arr=read_pose(d/'position_array_benchmark2.txt')
    np.testing.assert_allclose(time_of_day(arr),t_req,atol=1e-6,rtol=0)
    rotation=np.stack([arr[f'rotation_{i}{j}'] for i in (1,2,3) for j in (1,2,3)],axis=-1).reshape(-1,3,3)
    origin=xyz(arr)
    if args.microphone_centroid:
        channels = (json.loads((args.run.parent/'configuration.json').read_bytes())['channels']
                    if args.task3_recording else row['channels'])
        assert channels == list(range(8))
        microphones=np.stack([np.column_stack([arr[f'mic{i}_{axis}'] for axis in 'xyz'])
                              for i in range(1,9)])
        origin=microphones.mean(axis=0)
    truth=[]
    activity=[]
    center_activity=[]
    if args.challenge_vad_dir:
        tag='-'.join(Path(row['source']).parts[:3])
        path=args.challenge_vad_dir/(tag+'.npz')
        receipt=json.loads(path.with_suffix('.json').read_bytes())
        assert receipt['audio']==row['source'] and receipt['mapping_sha256']==hashlib.sha256(path.read_bytes()).hexdigest()
        with np.load(path, allow_pickle=False) as archive:
            challenge={k:archive[k] for k in archive.files}
        tracker=challenge['valid_tracker_indices']
        np.testing.assert_array_equal(tracker,np.flatnonzero(req['valid_flag']==1))
    for file in sorted(d.glob('position_source_*.txt')):
        speaker=file.stem.removeprefix('position_source_')
        traj=read_pose(file)
        np.testing.assert_allclose(time_of_day(traj),t_req,atol=1e-6,rtol=0)
        rel=xyz(traj)[ix]-origin[ix]
        # LOCATA's R'*(source-array), then angle in the Cartesian axes used to encode the microphones.
        local=np.einsum('tji,tj->ti',rotation[ix],rel)
        truth.append(np.degrees(np.arctan2(local[:,1],local[:,0]))%360)
        vad_reference='source' if args.source_activity else 'benchmark2'
        vad=np.loadtxt(d/f'VAD_{vad_reference}_{speaker}.txt',skiprows=1,dtype=np.int8)
        assert len(vad)==info.frames
        center_activity.append(vad[sample])
        if args.challenge_vad_dir:
            projected=np.zeros(len(req),dtype=np.int8)
            projected[tracker]=challenge[speaker]
            activity.append(projected[ix])
        else:
            activity.append(vad[sample])
    truth,activity=np.stack(truth),np.stack(activity)
    valid=(req['valid_flag'][ix]==1)&(activity.sum(axis=0)==1)&(t_array>=t_req[0])&(t_array<=t_req[-1])
    tgt=truth[activity.argmax(axis=0),np.arange(len(pred))]
    det=valid&(pred<len(bins))
    err=np.abs((bins[pred[det]]-tgt[det]+180)%360-180)
    conditional=np.abs((bins[probs[valid,:-1].argmax(axis=1)]-tgt[valid]+180)%360-180)
    if args.frame_export:
        # A separate trace retains all windows, including tracker gaps, silence and overlap.
        index=len(report)
        frame_arrays[f'ref_{index}']=tgt
        frame_arrays[f'pred_{index}']=np.where(pred<len(bins),bins[np.minimum(pred,len(bins)-1)],np.nan)
        frame_arrays[f'activity_count_{index}']=activity.sum(axis=0)
        if args.all_source_angles:
            frame_arrays[f'source_angles_{index}']=truth
            frame_arrays[f'source_activity_{index}']=activity
        frame_arrays[f'tracker_ok_{index}']=(req['valid_flag'][ix]==1)&(t_array>=t_req[0])&(t_array<=t_req[-1])
        frame_arrays[f'err_{index}']=err
        frame_arrays[f'external_pred_{index}']=bins[probs[:,:-1].argmax(axis=1)]
        frame_arrays[f'external_err_{index}']=conditional
    report.append(dict(source=row['source'],evaluated_centers=int(valid.sum()),detected=int(det.sum()),
                       no_source=int((valid&~det).sum()),sum_angular_error=float(err.sum()),correct_within_10=int((err<=10).sum()),
                       external_vad_error_sum=float(conditional.sum()),external_vad_correct=int((conditional<=10).sum())))
    if args.recorded_clock:
        report[-1]['max_abs_center_clock_difference_sec']=float(np.max(np.abs(t_array-nominal)))
    if args.challenge_vad_dir:
        selected=(req['valid_flag'][ix]==1)&(t_array>=t_req[0])&(t_array<=t_req[-1])
        direct=np.stack(center_activity)
        report[-1].update(tracking_samples_sha256=receipt['mapping_sha256'],
                          changed_source_activity_centers=int(np.any(activity[:,selected]!=direct[:,selected],axis=0).sum()),
                          changed_single_active_selection=int(np.count_nonzero(
                              (activity[:,selected].sum(axis=0)==1)!=(direct[:,selected].sum(axis=0)==1))))
def summarize(items):
    val=sum(r['evaluated_centers'] for r in items)
    det=sum(r['detected'] for r in items)
    return dict(recordings=len(items),single_active_valid_centers=val,detected=det,
                MAE_detected_deg=sum(r['sum_angular_error'] for r in items)/det if det else None,
                Acc10_all_valid_percent=100*sum(r['correct_within_10'] for r in items)/val if val else None,
                external_vad_37_class_MAE_deg=sum(r['external_vad_error_sum'] for r in items)/val if val else None,
                external_vad_37_class_Acc10_percent=100*sum(r['external_vad_correct'] for r in items)/val if val else None)
tasks=('task3',) if args.task3_recording else ('task1','task2')
doc=dict(protocol='One labeled speaker at window center, closest tracking time with validity checked, Cartesian geometry. Missed source counts against Acc10.',angle_bins_degrees=bins.tolist(),per_recording=report,
         summary={task:summarize([r for r in report if '/'+task+'/' in r['source']]) for task in tasks})
doc['per_split']={split:summarize([r for r in report if r['source'].startswith(split+'/')]) for split in ('dev','eval')}
if not args.pilot and not args.task3_recording:
    keys=('MAE_detected_deg','Acc10_all_valid_percent','external_vad_37_class_MAE_deg','external_vad_37_class_Acc10_percent')
    doc['equal_split_average']={k:float(np.mean([s[k] for s in doc['per_split'].values()])) for k in keys}
name='single-active-diagnostic.json'
if args.microphone_centroid:
    doc['reference_origin']='World-space centroid of tracked NAO microphones 1 through 8; paper Appendix B equations 6–7.'
    name='single-active-centroid-diagnostic.json'
if args.recorded_clock:
    doc['frame_clock']='Timestamp of the original audio sample nearest the window center.'
    name=name.replace('-diagnostic.json','-clock-diagnostic.json')
if args.challenge_vad_dir:
    doc['protocol']='Diagnostic using LOCATA organizer VAD projected onto valid optical tracking timestamps, one active source at the nearest tracker frame.'
    name=name.replace('-diagnostic.json','-challenge-vad-diagnostic.json')
if args.source_activity:
    doc['activity_reference']='Manual playback source VAD sampled at each original audio center.'
    name=name.replace('-diagnostic.json','-source-vad-diagnostic.json')
if args.frame_export:
    np.savez_compressed(args.frame_export,**frame_arrays)
else:
    (args.run/name).write_text(json.dumps(doc,indent=2)+'\n')
print(doc['summary'])
