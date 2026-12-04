"""Check DOA error against LOCATA optical positions on local, physically recorded audio."""
import importlib.util
from scipy.signal import resample_poly
import soundfile as sf
from study import *
from common.data_adapters.audio_features import Array, distance

art=ROOT.parent/'baseline/.artifacts';script=ROOT.parent/'baseline/recipes/spatex_research_dicit_20261130.py'
spec=importlib.util.spec_from_file_location('tracked_geometry',script);measured=importlib.util.module_from_spec(spec);spec.loader.exec_module(measured)
# Native angles measured from the positive x axis; restrict the horizontal front
# hemisphere to avoid the left-right-symmetric array's front/back degeneracy.
results=[];inventory=[]
for rec in measured.recordings():
    base=art/'data/locata-dicit-dev'/rec;geom=measured.geometry(rec);pos=geom['mic_local']
    xy=pos[:,:2];mics=np.flatnonzero(abs(pos[:,2]-np.median(pos[:,2]))<.01)
    engine=Array(xy[mics],np.arange(181));center=xy[mics].mean(axis=0)
    f=base/'audio_array_dicit.wav'
    x,sr=sf.read(f,always_2d=True,dtype='float32');assert sr==48000 and x.shape[1]==geom['n_mics']
    y=resample_poly(x[:,mics],1,3,axis=0)
    speakers=[a['name'] for a in geom['sources']]
    vad=np.column_stack([np.loadtxt(base/f'VAD_dicit_{s}.txt',skiprows=1,dtype=np.int8) for s in speakers])
    assert len(vad)==len(x)
    src=np.array([s['local'] for s in geom['sources']]);ref=np.rad2deg(np.arctan2(src[:,1]-center[1],src[:,0]-center[0]))%360
    assert np.all(ref<=180),ref
    radius=np.linalg.norm(src-np.r_[center,np.mean(pos[mics,2])],axis=1)
    inventory.append(dict(recording=rec,sources=len(src),duration_s=len(x)/sr,mics_1based=' '.join(str(int(i+1)) for i in mics),optical_angles_deg=json.dumps(list(ref)),distances_m=json.dumps(list(radius)),
                          microphone_rigidity_m=geom['rigid_dev_m'],max_source_displacement_m=max(s['moved_m'] for s in geom['sources'])))
    # Non-overlapping 0.25-second frames; the source VAD selects only windows
    # containing one source for >=80% of the samples and no other active source.
    for idx,start in enumerate(range(0,len(x)-12000+1,12000)):
        duty=vad[start:start+12000].mean(axis=0)
        if np.count_nonzero(duty)>1 or duty.max()<.8:continue
        who=int(np.argmax(duty));theta=engine(y[start//3:(start+12000)//3])
        nearest=int(np.argmin(distance(ref,theta)))
        results.append(dict(recording=rec,window=idx,start_s=start/sr,sources=len(ref),source=speakers[who],duty=duty[who],estimated_deg=theta,reference_deg=ref[who],
                            angle_error_deg=distance(theta,ref[who]),source_distance_m=radius[who],nearest_optical_seat=speakers[nearest],misassigned=nearest!=who))
csv(pd.DataFrame(inventory),out(5)/'locata_geometry.csv')
z=pd.DataFrame(results);csv(z,out(5)/'locata_tracked_windows.csv')
if len(z):
    tab=z.groupby(['recording','sources']).agg(windows=('window','size'),mae_deg=('angle_error_deg','mean'),median_deg=('angle_error_deg','median'),maximum_deg=('angle_error_deg','max'),seat_errors=('misassigned','sum')).reset_index()
    csv(tab,out(5)/'locata_tracked_summary.csv')
