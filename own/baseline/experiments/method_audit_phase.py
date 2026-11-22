"""Physical checks of the frozen localization model under specified coordinate and gain conventions."""
from itertools import combinations
from pathlib import Path
import json
import numpy as np
from scipy.signal import resample_poly
import soundfile as sf
from evaluation.io import digest,read_jsonl,write_jsonl
from evaluation.locata import angular_error,table
from baselines.phasecoder.extractor import PhaseCoderExtractor
OUT=Path('results/metrics/method_reliability/phasecoder')
BASE=Path('results/metrics/phasecoder_locata/eval')
GAIN=Path('results/metrics/phasecoder_locata_transfer/eval/shared_gain8')

def decode(k,profile):
    if k==37:return None
    return k*360/37 if profile=='colab' else -180+10*k

def summary(rows):
    angles=[r['err'] for r in rows if r['err'] is not None]
    correct=sum(x<=10 for x in angles)
    dist=[r['distance_error_m'] for r in rows if r['distance_error_m'] is not None]
    return dict(distance_covered=len(dist),distance_conditional_MAE_m=float(np.mean(dist)) if dist else None,frames=len(rows),sources=sum(r['n'] for r in rows),covered=len(angles),correct=correct,
        Acc10=correct/len(rows),conditional_MAE=float(np.mean(angles)) if angles else None,source_recall=correct/sum(r['n'] for r in rows))

def real():
    scores=[];delay_rows=[];gains=[];cosines=[]
    for path in sorted(BASE.glob('task*.jsonl')):
        base=read_jsonl(path);gain=read_jsonl(GAIN/path.name)
        assert len(base)==len(gain)
        folder=Path('data_external/locata')/base[0]['recording']
        audio,sr=sf.read(folder/'audio_array_benchmark2.wav',always_2d=True)
        assert sr==48000 and audio.shape[1]==12
        xyz=table(folder/'position_array_benchmark2.txt')[[f'mic{i}_{a}' for i in range(1,9) for a in 'xyz']].iloc[0].to_numpy().reshape(8,3)
        peaks=gain[0]['common_gain'];gains.append(peaks)
        for raw,scaled in zip(base,gain,strict=True):
            assert raw['sources']==scaled['sources'] and raw['frame']==scaled['frame'] and raw['original_start_sample']==scaled['original_start_sample']
            active=[s for s in raw['sources'] if s['activity_fraction']>=.5]
            if not active:continue
            for level,row in [('raw',raw),('common',scaled)]:
                for decoder in ('colab','signed'):
                    ang=decode(row['azimuth_bin'],decoder)
                    scores.append(dict(session=raw['recording'],frame=raw['frame'],gain=level,decoder=decoder,n=len(active),
                        bin=row['azimuth_bin'],distance_bin=row['distance_bin'],elevation_bin=row['elevation_bin'],
                        distance_error_m=None if len(active)!=1 or row['distance_bin']==12 else
                        abs(.1+row['distance_bin']*5.9/12-active[0]['distance_m']),err=None if ang is None else float(min(angular_error(ang,s['azimuth_degrees']) for s in active))))
            # Cross-check propagation direction on every single-source task1 active window.
            if '/task1/' not in raw['recording']:continue
            a=raw['original_start_sample'];x=audio[a:a+12000,:8]
            spec=np.fft.rfft(x*np.hanning(len(x))[:,None],n=32768,axis=0)
            src=table(folder/('position_source_'+active[0]['speaker']+'.txt'))[list('xyz')].iloc[0].to_numpy()
            delays=np.linalg.norm(xyz-src,axis=1)/343*sr
            measured=[];truth=[];reverse=[]
            for i,j in combinations(range(8),2):
                cross=spec[:,i]*spec[:,j].conj()
                corr=np.fft.irfft(cross/np.maximum(np.abs(cross),1e-14),n=32768)
                limit=int(np.ceil(np.linalg.norm(xyz[i]-xyz[j])/343*sr))+1
                lags=np.arange(-limit,limit+1);lag=int(lags[np.argmax(corr[lags])])
                measured.append(lag);truth.append(delays[i]-delays[j]);reverse.append(delays[7-i]-delays[7-j])
            obs=np.asarray(measured);t=np.asarray(truth)
            delay_rows.append(dict(recording=raw['recording'],frame=raw['frame'],true_delay_mae_samples=float(np.abs(obs-t).mean()),
                inverted_mae_samples=float(np.abs(obs+t).mean()),reversed_channel_mae_samples=float(np.abs(obs-reverse).mean())))
    write_jsonl(OUT/'real_frames.jsonl',scores);write_jsonl(OUT/'real_tdoa.jsonl',delay_rows)
    groups={}
    for gain in ('raw','common'):
        for dec in ('colab','signed'):
            for scope in ('single','multiple'):
                group=[r for r in scores if r['gain']==gain and r['decoder']==dec and (r['n']==1)==(scope=='single')]
                groups['/'.join([gain,dec,scope])]=summary(group)
    return dict(groups=groups,common_gain_range=[min(gains),max(gains)],geometry_clock=dict(windows=len(delay_rows),pairs_per_window=28,sr=48000,
        **{k:float(np.mean([r[k] for r in delay_rows])) for k in ('true_delay_mae_samples','inverted_mae_samples','reversed_channel_mae_samples')}))

def controlled():
    folder=Path('data_external/locata/dev/task1/recording1/benchmark2')
    p=sorted(folder.glob('audio_source_*.wav'))[0];dry,sr=sf.read(p,dtype='float64')
    assert sr==48000 and dry.ndim==1
    dry=resample_poly(dry,1,3);xyz=table(folder/'position_array_benchmark2.txt')[[f'mic{i}_{a}' for i in range(1,9) for a in 'xyz']].iloc[0].to_numpy().reshape(8,3)
    xyz=xyz-xyz.mean(0)
    block=4600;chunks=dry[:len(dry)//block*block].reshape(-1,block)
    order=np.argsort(-np.mean(chunks**2,axis=1),kind='stable')[:8];assert len(order)==8
    directions=np.arange(0,360,30)
    rot=np.array([[0,-1,0],[1,0,0],[0,0,1]],float)
    model=PhaseCoderExtractor();rows=[]
    for az in directions:
        src=np.array([np.cos(np.deg2rad(az)),np.sin(np.deg2rad(az)),0.])*2
        distances=np.linalg.norm(xyz-src,axis=1);delays=(distances-distances.min())/343*16000
        audio=[]
        for i in order:
            t=np.arange(4000)+200
            audio.append(np.stack([np.interp(t-delay,np.arange(block),chunks[i])/distance for delay,distance in zip(delays,distances)],axis=-1))
        wave=np.concatenate(audio).astype('float32');wave*=.9/np.abs(wave).max()
        for mode,x,m,expected in [('native',wave,xyz,az),('joint_permutation',wave[:,::-1],xyz[::-1],az),
             ('rotate_coordinates',wave,xyz@rot.T,(az+90)%360)]:
            pred=model.extract(x,16000,m)
            for i,k in enumerate(pred['azimuth'].argmax(1)):
                for dec in ('colab','signed'):
                    angle=decode(int(k),dec)
                    rows.append(dict(profile=mode,decoder=dec,physical_deg=int(az),expected_deg=int(expected),snippet=int(order[i]),bin=int(k),
                        distance_bin=int(pred['distance'][i].argmax()),elevation_bin=int(pred['elevation'][i].argmax()),
                        distance_error_m=None if pred['distance'][i].argmax()==12 else abs(.1+int(pred['distance'][i].argmax())*5.9/12-2),n=1,err=None if angle is None else float(angular_error(angle,expected))))
    write_jsonl(OUT/'known_bearings.jsonl',rows)
    return dict(weights=model.checkpoint_sha256,dry_source=str(p),dry_sha256=digest(p),microphone_positions_m=xyz.tolist(),speeds_m_s=343,
        source_distance_m=2,range_degrees=directions.tolist(),distinct_dry_windows=len(order),
        summaries={mode+'/'+d:summary([r for r in rows if r['profile']==mode and r['decoder']==d]) for mode in ['native','joint_permutation','rotate_coordinates'] for d in ['colab','signed']})
def main():
    OUT.mkdir(exist_ok=True,parents=True)
    obj=dict(code=digest(__file__),original=real(),synthetic_direct_path=controlled())
    (OUT/'summary.json').write_text(json.dumps(obj,indent=2))
if __name__=='__main__':main()
