from pathlib import Path
import importlib.util
import shutil
import subprocess
from tempfile import TemporaryDirectory
from common import *
from enrolled_activity import paired_batch

def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

def output(m,b,aux):
    logits=[]
    hook=m.activity_head.register_forward_hook(lambda _m,_a,out:logits.append(out))
    try:
        y,loss=m(b['mixture'],b['target'],b['enrollment'],b['azim_vec'],mic_mask=b['mic_mask'],mic_xyz=b['mic_xyz'],**aux)
    finally:
        hook.remove()
    # Use the native loss, including its shared-encoder and extraction branches.
    p=[*m.azim_embedding.parameters(), *m.activity_head.parameters()]
    grads=torch.autograd.grad(loss,p)
    n=len(list(m.azim_embedding.parameters()))
    return y.detach(),loss.detach(),logits[0].detach(),torch.cat([g.flatten() for g in grads[:n]]),torch.cat([g.flatten() for g in grads[n:]])

def main():
    with TemporaryDirectory(dir=OUT) as tmp:
        root=Path(tmp)
        dest=root/'src/training'
        dest.mkdir(parents=True)
        for f in ('dataset.py','network_TACDeFTAN2.py'):
            shutil.copyfile(TREE/'src/training'/f,dest/f)
        subprocess.run(['patch','--quiet','--batch','-p1','-i',str(OUT/'enrolled-activity.patch')],cwd=root,check=True)
        dataset=load(dest/'dataset.py','test_dataset')
        patched=load(dest/'network_TACDeFTAN2.py','test_network')
        baseline=model('hold3').eval()
        fixed=patched.Net(**cfg['model_params']).eval()
        fixed.load_state_dict(baseline.state_dict(),strict=True)
        s=scene('gate',0)
        # First short window with differing activity, without looking at any network score.
        for lo in range(0,16000-2048+1,2048):
            window=slice(lo,lo+2048)
            x=s['batch']['mixture'][...,window].contiguous()
            refs=s['images'][...,window].contiguous()
            padded,_=baseline.pad_signal(x)
            frames=1+padded.shape[-1]//baseline.hop
            labels=[baseline._compute_oracle_activity(refs[i:i+1],s['batch']['mic_mask'],frames) for i in [0,1]]
            if not torch.equal(*labels):
                break
        else:
            raise AssertionError('No discordant activity labels in registered test scene')
        cropped=dict(batch=dict(s['batch'],target=refs[:1],mixture=x),images=refs,cues=s['cues'])
        results=[]
        for t in (0,1):
            batch=paired_batch(cropped,t)
            # Exercise the dataset collator and the same kwargs path used by train_epoch_accumulated.
            collated=dataset.array_agnostic_collate_fn([{k:v[0] for k,v in batch.items() if k!='metadata'}])
            aux=dataset.model_auxiliary_kwargs(collated,torch.device('cpu'))
            assert list(aux)==['enrolled_activity_target'] and torch.equal(aux['enrolled_activity_target'],refs[:1])
            original=output(baseline,collated,{})
            default=output(fixed,collated,{})
            assert all(torch.equal(a,b) for a,b in zip(original,default))
            corrected=output(fixed,collated,aux)
            y,loss,logits,direction,activity=original
            y2,new_loss,logits2,direction2,activity2=corrected
            assert torch.equal(y,y2) and torch.equal(logits,logits2) and torch.equal(direction,direction2)
            bce=torch.nn.functional.binary_cross_entropy_with_logits
            expected=.1*(bce(logits,labels[0])-bce(logits,labels[t]))
            torch.testing.assert_close(new_loss-loss,expected,rtol=1e-5,atol=2e-7)
            activity_delta=float((activity-activity2).norm())
            assert (activity_delta==0)==(t==0)
            if t==0:
                assert torch.equal(loss,new_loss)
            results.append(dict(cue=t,old_loss=float(loss),new_loss=float(new_loss),
                                expected_weighted_BCE_delta=float(expected),activity_parameter_gradient_delta_l2=activity_delta))
        with torch.inference_mode():
            args=(batch['mixture'],None,batch['enrollment'],batch['azim_vec'])
            kw=dict(mic_mask=batch['mic_mask'],mic_xyz=batch['mic_xyz'])
            infer=baseline(*args,**kw)
            assert torch.equal(fixed(*args,**kw),infer) and torch.equal(fixed(*args,**kw,**aux),infer)
    finish('activity-regression.json',dict(scene='gate-00',crop_start=lo,frames=frames,
            disagreeing_frames=int((labels[0]!=labels[1]).sum()),checks=results,wave_and_direction_grad_bitwise_equal=True,
            default_path_equal=True,unlabeled_inference_equal=True,patch_sha=sha(OUT/'enrolled-activity.patch')))
if __name__=='__main__':
    main()
