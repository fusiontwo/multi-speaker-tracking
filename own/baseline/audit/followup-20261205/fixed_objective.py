"""Measure the two cues, their actual source targets and the loss at the new matched endpoint."""
from pathlib import Path
import sys
import os

here=Path(__file__).resolve().parent
single=here.parent/'completion-20261203/spatex/single'
root=here.parents[1]
arm=sys.argv[1]
assert arm in ('single','paired','corrected') and os.environ['CUDA_VISIBLE_DEVICES']==''
if arm=='corrected':
    sys.path.insert(0,str(root/'audit/spatex-full-pair-training/direction/corrected'))
    import local
    local.modules()
sys.path.insert(0,str(single))
import functional as f
from functional import s,torch
torch.set_num_threads(2);torch.set_num_interop_threads(1)
folder=f.OUT.parent/'matched-supervision'/arm/'one'
out=here/'fixed-objective';out.mkdir(exist_ok=True)
dest=out/(arm+'.json')
if dest.exists():raise SystemExit(0)
row=s.read(folder/'eval-128.json')
cp_path=folder/'checkpoint-128.pt'
if not cp_path.exists():
    os.link(folder/'checkpoint.pt',cp_path)
if s.sha(cp_path)!=row['checkpoint_sha']:raise RuntimeError('Requested endpoint no longer at active path')
cp=torch.load(cp_path,map_location='cpu',mmap=True,weights_only=False)
assert cp['stage_step']==128 and cp['binding']['arm']==arm
cfg=s.read(s.CFG)['model_params']
model=f.net.Net(**cfg).eval();model.load_state_dict(cp['model'])
meta=s.read(s.HERE/'preflight.json')
only=dict(sets={'gate':{'rows':meta['sets']['gate']['rows'][:1]}})
scene,=f.scene_table('gate',only)
saved={}
def capture(label):
    def hook(module,args,value):saved[label]=value.detach().clone()
    return hook
for i,mod in enumerate(model.azim_embedding):mod.register_forward_hook(capture('gate'+str(i)))
model.decoder.register_forward_hook(capture('decoded_spectrogram'))
model.activity_head.register_forward_hook(capture('activity'))
def differences(a,b):
    return {key:float((a[key]-b[key]).norm()/a[key].norm().clamp_min(1e-12)) for key in a}
def terms(mix,mask,pred,target,activity,activity_target):
    spatial=f.net.spatial_fidelity_losses(pred,target,mask,model.win,model.hop,
        smoothing_frames=cfg['coherence_smoothing_frames'],energy_floor_db=cfg['spatial_energy_floor_db'],eps=cfg['spatial_loss_eps'])
    truth=model._compute_oracle_activity(activity_target,mask,activity.shape[-1])
    return dict(pcm=float(f.net.masked_pcm_loss(mix,pred,target,mask,model.win,model.hop)),
                activity=float(cfg['act_loss_weight']*torch.nn.functional.binary_cross_entropy_with_logits(activity,truth)),
                ipd=float(cfg['ipd_loss_weight']*spatial['ipd_loss']),coherence=float(cfg['coherence_loss_weight']*spatial['coherence_loss']))
rows=[]
with torch.inference_mode():
    for level in (0,-9):
        records=[];captures={}
        for name,j,en in [('target0',0,0),('target1_fixed_enrollment',1,0),('target1_matched_enrollment',1,1)]:
            batch,images=f.batch(scene,j,level,False,False)
            batch['enrollment']=scene['enrollments'][en]
            mix,gt,enroll,cue,mask,xyz,_=f.ds.unpack_batch(batch,'cpu')
            opts={'enrolled_activity_target':images[en:en+1]} if arm=='corrected' else {}
            pred,native_loss=model(mix,gt,enroll,cue,mic_mask=mask,mic_xyz=xyz,**opts)
            captures[name]={**saved,'wave':pred.detach().clone()}
            costs=[]
            for target in (j,1-j):
                desired=images[target:target+1]
                costs.append(terms(mix,mask,pred,desired,saved['activity'],images[en:en+1] if arm=='corrected' else desired))
            assert abs(sum(costs[0].values())-float(native_loss))<1e-4
            # Hold the requested reference, mixture and predicted activity fixed.
            # Substitute only the waveform, using each actual component image in turn.
            activity_target=images[en:en+1] if arm=='corrected' else gt
            oracle_wave=terms(mix,mask,images[j:j+1],gt,saved['activity'],activity_target)
            distractor_wave=terms(mix,mask,images[1-j:2-j],gt,saved['activity'],activity_target)
            scores=[float(f.si_snr(pred[0,0].double().numpy(),im[0].double().numpy())) for im in images]
            mix_score=float(f.si_snr(mix[0,0].double().numpy(),images[j,0].double().numpy()))
            records.append(dict(route=name,target=j,enrollment=en,correct=costs[0],wrong=costs[1],
                                oracle_wave=oracle_wave,distractor_wave=distractor_wave,
                                chosen=max(range(2),key=scores.__getitem__),requested_si_snri=scores[j]-mix_score))
        cue_change=differences(captures['target0'],captures['target1_fixed_enrollment'])
        enroll_change=differences(captures['target1_fixed_enrollment'],captures['target1_matched_enrollment'])
        rows.append(dict(relative_second_speaker_db=level,rows=records,direction_only_relative_l2=cue_change,
                         enrollment_only_relative_l2=enroll_change))
s.dump(dest,dict(arm=arm,checkpoint=str(cp_path),checkpoint_sha=row['checkpoint_sha'],global_step=cp['global_step'],
                 stage_step=128,precision='native CPU FP32; one training scene; diagnostic',rows=rows))
if all((out/(name+'.json')).exists() for name in ('single','paired','corrected')):
    from statistics import mean
    summary={}
    for name in ('single','paired','corrected'):
        source=s.read(out/(name+'.json'))
        history=torch.load(source['checkpoint'],map_location='meta',mmap=True,weights_only=False)['training_curve']
        assert [r['step'] for r in history]==list(range(1,129))
        summary[name]=dict(loss_by_16_updates=[mean(r['loss'] for r in history[i:i+16]) for i in range(0,128,16)],
                           checkpoint=source['checkpoint'],mean_train_seconds=mean(r['seconds'] for r in history),
                           quiet_target_si_snri=source['rows'][1]['rows'][1]['requested_si_snri'])
    s.dump(out/'curves.json',summary)
