"""Free-field anechoic propagation of the same measured source to a seven-sensor array."""
from itertools import product
from scipy.signal import fftconvolve
from study import *
from common.data_adapters.audio_features import notsofar,load,distance
import soundfile as sf
arr=notsofar();data=aligned()
# One deterministic different-speaker pair per meeting, chosen without inspecting any errors.
views=pd.read_csv(ROOT/'manifests/V/evaluation.csv').set_index(KEY)
rows=[]
def propagation(x,deg,radius):
    source=radius*np.array([np.cos(np.deg2rad(deg)),np.sin(np.deg2rad(deg))])
    dist=np.linalg.norm(arr.xy-source,axis=1);delay=(dist-dist.min())/343*16000
    hlen=65;time=np.arange(hlen)-24
    h=np.array([np.sinc(time-t)*np.hanning(hlen)/dd for t,dd in zip(delay,dist)])
    return np.stack([fftconvolve(x,hc,mode='same') for hc in h],axis=1).astype('float32')
for mid,g in data.groupby('meeting_id'):
    chosen=g.sort_values('utterance_id').drop_duplicates('speaker').head(2)
    if len(chosen)<2:continue
    for row in chosen.itertuples():
        x=load([ROOT/'data'/views.loc[(mid,row.utterance_id),'channel']],row.start_time,row.end_time)[:,0]
        speaker_idx=list(chosen.speaker).index(row.speaker)
        for separation,radius,swap in product([2,5,10,15,30,60,90],[.3,1.,2.],[False,True]):
            centers=np.array([25,25+separation]);true=centers[1-speaker_idx if swap else speaker_idx]
            theta=arr(propagation(x,true,radius));guess=np.argmin(distance(centers,theta))
            rows.append(dict(meeting_id=mid,utterance_id=row.utterance_id,distance_m=radius,separation=separation,swapped=swap,true_angle=true,estimated_angle=theta,angular_error=distance(theta,true),identity_error=int(guess!=speaker_idx)))
tab=pd.DataFrame(rows);csv(tab,out(5)/'direct_path_simulation.csv')
summary=[]
for keys,g in tab.groupby(['distance_m','separation','swapped']):
    rate,lo,hi=cluster(g,g.identity_error,np.ones(len(g)))
    summary.append(dict(zip(['distance_m','separation','swapped'],keys))|dict(n=len(g),meetings=g.meeting_id.nunique(),sae=rate,low=lo,high=hi,mean_doa_error=g.angular_error.mean()))
csv(pd.DataFrame(summary),out(5)/'simulation_summary.csv')
dump(dict(status='PARTIAL',expected_samples=len(tab),processed_samples=len(tab),failed_samples=0,verification_status='Direct-path RIR factorial; same waveforms and exact simulated angles, enrollment seat anchors fixed',blocker='Measured physical talker positions, movements and RT60 absent for NOTSOFAR',next_action='Report known-seat simulation separately from enrollment-derived natural strata'),out(5)/'simulate_status.json')
