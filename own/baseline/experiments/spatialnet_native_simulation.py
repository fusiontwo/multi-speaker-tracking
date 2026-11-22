"""Pair a verified partial SpatialNet and the MCA pilot on the same original simulation targets."""
import json
from pathlib import Path
import time
import numpy as np
import soundfile as sf
import torch
from scipy.optimize import linear_sum_assignment
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from baselines.spatialnet.system import SpatialSystem
from evaluation.io import digest,read_jsonl,write_jsonl
from evaluation.metrics import si_sdr

M=Path('results/metrics')
INIT=M/'spatialnet_full_source_local'
TRAIN=M/'spatialnet_verified_first_update'
MCA=M/'mca_original_simulation'
OUT=M/'spatialnet_original_sim_transfer'
SRC=Path('data_external/notsofar_simulation_ranges/receipt.json')


def main():
    OUT.mkdir(exist_ok=True)
    verified=json.loads((TRAIN/'completion.json').read_text());snapshot=TRAIN/'trained.pt'
    if digest(snapshot)!=verified['model_sha256'] or digest(TRAIN/'initial.pt')!=verified['template_sha256']:
        raise ValueError('Expected independently matched first-step weights and their initialization')
    conf=json.loads((INIT/'protocol.json').read_text())['config']
    torch.set_num_threads(3)
    models={}
    for name,weight in [('initial',TRAIN/'initial.pt'),('first_update',snapshot)]:
        net=SpatialSystem(conf);net.load_state_dict(torch.load(weight,weights_only=True,map_location='cpu')['state_dict'],strict=True)
        models[name]=net.eval()
    source=json.loads(SRC.read_text())['records']
    train={r['source'] for r in source if r['split']=='train'};val={r['source'] for r in source if r['split']=='val'}
    if train & val or len(train)!=3 or len(val)!=3:raise ValueError('Original split changed')
    native=read_jsonl(MCA/'beamforming/sources.jsonl')
    matched={(d['source'],d['crop_start_sample'],d['slot']):d for d in native}
    probes={k:[] for k in ['reference_log_spectrum','initial','first_update']}
    clock=[];rows=[];parity=[];waveforms=[]
    for r in source:
        if digest(r['arrays'])!=r['arrays_sha256']:raise ValueError('Changed original simulation arrays')
        c=np.load(r['arrays']);meta=json.loads(Path(r['metadata']).read_text())['columns']
        mix=c['mixture'].astype('float32')/float(meta['mixture_scale']['values'])
        early=c['gt_spk_direct_early_echoes'][:,0,:]/float(meta['gt_spk_direct_early_echoes_scale']['values'])
        x=torch.from_numpy(mix.T.copy()).float()[None]
        with torch.inference_mode():
            power=models['initial'].stft.stft(x[:,0])[0][0].abs().clamp_min(1e-12).log().T.numpy()
        indices=np.arange(len(power))*conf['stft']['n_hop']
        valid=(indices>=256)&(indices+256<len(mix))
        tags=c['gt_spk_activity_scores'][indices.clip(0,len(mix)-1)]
        valid &= (tags!=0).all(1)
        probes['reference_log_spectrum'].append(power[valid])
        clock.extend(dict(source=r['source'],crop=r['start_sample'],split=r['split'],frame_sample=int(i),concurrent=int((v>0).sum())) for i,v in zip(indices[valid],tags[valid]))
        for name,model in models.items():
            begin=time.perf_counter()
            with torch.inference_mode():
                waves,representation=model(x,return_representation=True)
                seconds=time.perf_counter()-begin;standard=model(x)
            diff=float((waves-standard).abs().max());parity.append(diff)
            if diff>1e-5 or representation.shape[2]!=len(power):raise ValueError('Representation extraction changed native model output or frame clock')
            probes[name].append(representation[0].mean(0).numpy()[valid])
            if name!='first_update' or r['split']!='val':continue
            active=[s for s in range(3) if matched[r['source'],r['start_sample'],s]['scored']]
            first,last=[matched[r['source'],r['start_sample'],0][k] for k in ('score_start','score_end')]
            estimates=standard[0].numpy()
            paths=[]
            for stream,w in enumerate(estimates):
                path=OUT/f"{r['source']}_{r['start_sample']}_s{stream}.wav";sf.write(path,w,16000,subtype='FLOAT')
                paths.append(dict(stream=stream,file=str(path),sha256=digest(path)))
            waveforms.extend(paths)
            scores=np.array([[si_sdr(early[first:last,s],w[first:last]) for w in estimates] for s in active])
            ra,rb=linear_sum_assignment(-scores)
            assign={active[a]:int(b) for a,b in zip(ra,rb)}
            for k,s in enumerate(active):
                baseline=matched[r['source'],r['start_sample'],s]
                raw=si_sdr(early[first:last,s],mix[first:last,0])
                if abs(raw-baseline['raw_SI_SDR_dB'])>.0005:raise ValueError('Unmatched raw-microphone reference')
                stream=assign.get(s)
                rows.append(dict(source=r['source'],crop=r['start_sample'],slot=s,active_slots=len(active),assigned_stream=stream,
                    output_capacity=2,spatialnet_SI_SDR_dB=None if stream is None else scores[k,stream],
                    both_streams_SI_SDR_dB=scores[k].tolist(),MCA_identified_SI_SDR_dB=baseline['beamformed_SI_SDR_dB'],
                    reference_SI_SDR_dB=baseline['raw_SI_SDR_dB'],scope='oracle reference assignment for blind outputs',
                    representation_forward_cpu_s=seconds,first_sample=first,end_sample=last))
    frames=np.array([z['concurrent'] for z in clock])
    is_train=np.array([z['split']=='train' for z in clock])
    fits={}
    for name,blocks in probes.items():
        matrix=np.concatenate(blocks)
        clf=make_pipeline(StandardScaler(),LogisticRegression(C=1.,max_iter=1000,random_state=2026))
        clf.fit(matrix[is_train],frames[is_train]);pred=clf.predict(matrix[~is_train])
        held=np.where(~is_train)[0]
        for i,v in zip(held,pred):clock[i][name]=int(v)
        y=frames[~is_train]
        fits[name]=dict(frames=len(y),features=matrix.shape[1],correct=int((pred==y).sum()),MAE=float(abs(pred-y).mean()),
            per_class={str(k):dict(frames=int((y==k).sum()),correct=int(((y==k)&(pred==k)).sum())) for k in np.unique(y)})
    write_jsonl(OUT/'targets.jsonl',rows);write_jsonl(OUT/'frame_count_probes.jsonl',clock)
    result=[]
    for label,block in [('capacity_matched',[r for r in rows if r['active_slots']<=2]),('all_assigned',[r for r in rows if r['assigned_stream'] is not None])]:
        d=np.array([[r['spatialnet_SI_SDR_dB'],r['MCA_identified_SI_SDR_dB']] for r in block])-np.array([r['reference_SI_SDR_dB'] for r in block])[:,None]
        pos=d>0
        result.append(dict(cohort=label,targets=len(block),mean_spatialnet_gain_dB=d[:,0].mean(),mean_MCA_gain_dB=d[:,1].mean(),
            SpatialNet_only=int((pos[:,0]&~pos[:,1]).sum()),MCA_only=int((~pos[:,0]&pos[:,1]).sum()),both=int(pos.all(1).sum()),neither=int((~pos).all(1).sum())))
    s=dict(original_scenes=6,heldout_crops=6,original_active_targets=len(rows),capacity_unassigned=sum(r['assigned_stream'] is None for r in rows),
        gain=result,probes=fits,train_probe_frames=int(is_train.sum()),validation_probe_frames=int((~is_train).sum()),representation_forward_max_abs=max(parity),
        checkpoint_sha256=verified['model_sha256'],initial_sha256=verified['template_sha256'],input_sha256=digest(SRC),
        matched_MCA_sha256=digest(MCA/'beamforming/summary.json'),target_table_sha256=digest(OUT/'targets.jsonl'),
        frame_table_sha256=digest(OUT/'frame_count_probes.jsonl'),outputs=waveforms,script_sha256=digest(__file__),
        scope='One real original-mixer optimization update. Probe predicts simultaneous active count on held-out original source frames from the last frequency-averaged representation or the raw log magnitude, using only the three released training scenes for fitting. The simple linear readout, unequal feature sizes and tiny training sample preclude inference about fully trained spatial encodings. For blind separation, one-to-one source assignment maximizes SI-SDR on known references. Unassigned sources are explicit. MCA uses oracle reference activity. The primary capacity-matched cohort requires at most two active slots over a crop.')
    (OUT/'summary.json').write_text(json.dumps(s,indent=2)+'\n')
    print(s['gain'],s['probes'],flush=True)


if __name__=='__main__':main()
