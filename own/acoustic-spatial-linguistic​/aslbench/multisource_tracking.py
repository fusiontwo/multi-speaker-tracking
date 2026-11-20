"""Synthetic moving sources and blind geometry/embedding tracking primitives.

The geometry here belongs to the simulator. It is not an estimate or a
calibration of the physical UMA-16 recording channel order.
"""
import itertools
import numpy as np
from scipy.optimize import linear_sum_assignment
from .common import SR
from .localization import circular_error


def render_source(dry,azimuth,distance,positions,room=(6.,5.,2.7),reflection=.45):
    """Retarded fractional-delay direct path plus six first-order image paths.

    Trajectory is evaluated at reception time (quasi-static propagation).
    Inverse-distance attenuation and a constant wall coefficient are explicit
    simplified simulation assumptions, not measured RIRs or measured RT60.
    """
    dry=np.asarray(dry,np.float32);positions=np.asarray(positions,float)
    sample=np.arange(len(dry),dtype=np.float64);times=sample/SR
    knots=(np.arange(len(azimuth))+.5)*.1
    angle=np.interp(times,knots,np.unwrap(np.deg2rad(azimuth)))
    center=np.array([room[0]/2,room[1]/2,1.4])
    src=np.stack([distance*np.cos(angle)+center[0],distance*np.sin(angle)+center[1],np.full(len(dry),center[2])],1)
    sensors=positions+center
    out=np.zeros((len(dry),len(positions)),np.float32)
    for axis,wall in [(None,None)]+[(a,w) for a in range(3) for w in [0,room[a]]]:
        if axis is None:image=src;gain=1.
        else:
            if reflection==0:continue
            image=src.copy();image[:,axis]=2*wall-image[:,axis];gain=reflection
        for m,sensor in enumerate(sensors):
            radius=np.sqrt(np.sum((image-sensor)**2,axis=1))
            out[:,m]+= (np.interp(sample-radius*SR/343.,sample,dry,left=0,right=0)*gain/np.maximum(radius,.05)).astype(np.float32)
    return out


def spectra(x,nfft=1024):
    count=int(len(x)/SR/.1);centers=(np.arange(count)+.5)*.1
    frames=[]
    for t in centers:
        a=round(t*SR)-nfft//2;b=a+nfft
        frame=np.zeros((nfft,x.shape[1]),np.float32);lo=max(0,a);hi=min(len(x),b)
        frame[lo-a:hi-a]=x[lo:hi];frames.append(frame*np.hanning(nfft)[:,None])
    return np.fft.rfft(np.stack(frames),axis=1),centers


def spatial_spectrum(x,positions,mask=None,distances=None):
    """Azimuth SRP-PHAT map, 2-degree grid, no source-count/trajectory input."""
    z,times=spectra(x);pairs=np.array(list(itertools.combinations(range(x.shape[1]),2)))
    az=np.arange(0.,360.,2.);units=np.stack([np.cos(np.deg2rad(az)),np.sin(np.deg2rad(az)),np.zeros(len(az))],1)
    interp=4;nfft=1024
    ranges=None
    if distances is None:
        lag=-(positions[pairs[:,0]]-positions[pairs[:,1]])@units.T*SR/343.*interp
    else:
        ranges=np.tile(np.asarray(distances,float),len(az));az=np.repeat(az,len(distances));units=np.repeat(units,len(distances),axis=0)
        candidates=units*ranges[:,None]
        radius=np.linalg.norm(positions[:,None,:]-candidates[None,:,:],axis=-1)
        lag=(radius[pairs[:,0]]-radius[pairs[:,1]])*SR/343.*interp
    low=np.floor(lag).astype(int);frac=lag-low
    band=(np.fft.rfftfreq(nfft,1/SR)>=200)&(np.fft.rfftfreq(nfft,1/SR)<=3500)
    response=[]
    for start in range(0,len(z),8):
        zz=z[start:start+8]
        cross=zz[:,:,pairs[:,0]]*zz[:,:,pairs[:,1]].conj()
        cross=cross/np.maximum(abs(cross),1e-12)*band[None,:,None]
        if mask is not None:cross*=mask[start:start+8,:,None]
        gcc=np.fft.irfft(cross.transpose(0,2,1),n=nfft*interp,axis=-1)
        index=np.arange(len(pairs))[:,None]
        score=((1-frac)*gcc[:,index,low%(nfft*interp)]+frac*gcc[:,index,(low+1)%(nfft*interp)]).mean(1)
        response.append(score)
    power=np.mean(abs(z)**2,axis=(1,2))
    return dict(times=times,azimuth=az,distance=ranges,scores=np.concatenate(response),power=power)


def detect_peaks(result,max_sources=3):
    scores=result['scores'];az=result['azimuth'];power=result['power']
    # Every generated recording has two seconds of independent background first.
    noise=float(np.mean(power[:15]));detections=[]
    for row,p in zip(scores,power):
        peaks=[]
        if p>max(2*noise,1e-10):
            median=float(np.median(row));mad=float(np.median(abs(row-median)))
            best=float(np.max(row));floor=max(median+3*mad,median+.35*(best-median))
            local=np.flatnonzero((row>np.roll(row,1))&(row>=np.roll(row,-1))&(row>floor))
            for j in local[np.argsort(row[local])[::-1]]:
                if all(circular_error(az[j],q)>=18 for q in peaks):peaks.append(float(az[j]))
                if len(peaks)==max_sources:break
        detections.append(peaks)
    return detections


def angle_tracks(detections,dt=.1,max_gap=.4):
    """Causal constant-angular-velocity association; no reference identities."""
    states={};history={};counter=0
    for frame,angles in enumerate(detections):
        t=(frame+.5)*dt
        live=[key for key,s in states.items() if t-s['time']<=max_gap+1e-8]
        used=set()
        if live and angles:
            predicted=[(states[key]['angle']+states[key]['velocity']*(t-states[key]['time']))%360 for key in live]
            cost=circular_error(np.array(predicted)[:,None],np.array(angles)[None,:])
            ii,jj=linear_sum_assignment(cost)
            for i,j in zip(ii,jj):
                if cost[i,j]>30:continue
                key=live[i];s=states[key];elapsed=t-s['time']
                velocity=((angles[j]-s['angle']+180)%360-180)/elapsed
                states[key]=dict(angle=angles[j],velocity=float(np.clip(.7*velocity+.3*s['velocity'],-90,90)),time=t)
                history[key].append((frame,angles[j]));used.add(j)
        for j,angle in enumerate(angles):
            if j in used:continue
            key=f'track_{counter}';counter+=1
            states[key]=dict(angle=angle,velocity=0.,time=t);history[key]=[(frame,angle)]
    arrays={}
    for key,points in history.items():
        if len(points)<3:continue
        a=np.full(len(detections),np.nan)
        indices=np.array([f for f,_ in points]);values=np.unwrap(np.deg2rad([v for _,v in points]))
        inside=np.arange(indices[0],indices[-1]+1)
        a[inside]=np.rad2deg(np.interp(inside,indices,values))%360
        arrays[key]=a
    return arrays


def beamform_track(x,positions,angles):
    valid=np.flatnonzero(np.isfinite(angles));out=np.zeros(len(x),np.float32)
    if not len(valid):return out
    samples=np.arange(len(x));times=samples/SR
    angle=np.interp(times,(valid+.5)*.1,np.unwrap(np.deg2rad(angles[valid])))
    units=np.stack([np.cos(angle),np.sin(angle),np.zeros(len(angle))],1)
    for m,pos in enumerate(positions):
        lag=-units@pos*SR/343.
        out+=np.interp(samples+lag,samples,x[:,m],left=0,right=0).astype(np.float32)/len(positions)
    # Support belongs to estimated tracks; no oracle VAD is used here.
    support=(times>=valid[0]*.1)&(times<(valid[-1]+1)*.1)
    out*=support
    return out


def localization_metrics(reference,predictions,truth,trajectories,duration,mapping=None):
    """One-to-one frame matches; misses stay in angular-recall denominators."""
    matched_errors=[];total=0;false=0;hits10=hits20=identity_hits=0
    last={};switches=fragments=0;matched_counts={};active_counts={}
    for frame,t in enumerate((np.arange(int(duration/.1))+.5)*.1):
        active=sorted({r['speaker'] for r in reference if r['start']<=t<r['end']})
        predicted=[]
        for p in predictions:
            channel=str(p.get('channel',p.get('track','')))
            trajectory=trajectories.get(channel)
            if p['start']<=t<p['end'] and trajectory is not None and frame<len(trajectory) and np.isfinite(trajectory[frame]):
                item=(p['speaker'],channel,float(trajectory[frame]))
                if item not in predicted:predicted.append(item)
        total+=len(active)
        for s in active:active_counts[s]=active_counts.get(s,0)+1
        if not active or not predicted:
            false+=len(predicted);continue
        angles=np.array([truth[int(s),frame] for s in active])
        cost=circular_error(angles[:,None],np.array([p[2] for p in predicted])[None,:])
        ii,jj=linear_sum_assignment(cost);localized=0
        for i,j in zip(ii,jj):
            e=float(cost[i,j]);matched_errors.append(e);hits10+=e<=10;hits20+=e<=20
            if e<=20:
                localized+=1;s=active[i];speaker=predicted[j][0]
                identity_hits+=(mapping or {}).get(speaker)==s
                matched_counts[s]=matched_counts.get(s,0)+1
                if s in last:
                    previous_frame,previous_id=last[s]
                    if frame==previous_frame+1:switches+=previous_id!=speaker
                    else:fragments+=1
                last[s]=(frame,speaker)
        false+=len(predicted)-localized
    return dict(reference_active_frames=total,assigned_pairs=len(matched_errors),
        assigned_azimuth_mae=float(np.mean(matched_errors)) if matched_errors else None,
        recall10=hits10/total if total else None,recall20=hits20/total if total else None,
        identity_localization_recall20=identity_hits/total if total else None,
        false_localizations=false,false_localizations_per_second=false/duration,
        localization_id_switches=int(switches),trajectory_fragments=int(fragments),
        per_speaker_localized_coverage={s:matched_counts.get(s,0)/n for s,n in active_counts.items()},
        matching='Global DER speaker permutation for identity recall; Hungarian angular matching per 100-ms frame; no double counting; misses retained')
