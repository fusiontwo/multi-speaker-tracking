"""Modified extractor: assign a fixed-4 estimate or its complement using only target steering."""
from pathlib import Path
import sys

import numpy as np
from scipy import signal
import torch

here = Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'resolution-20261207'))
from spatex_crossed_scenes import f, ds, s


def directional_reference(mixture, positions, angle):
    frequencies, _, spec = signal.stft(mixture,fs=8000,nperseg=256,noverlap=192,axis=-1)
    spectra = spec.transpose(1,0,2)
    covariance = spectra @ spectra.conj().transpose(0,2,1) / spectra.shape[-1]
    power = covariance.trace(axis1=1,axis2=2).real / len(positions)
    covariance += np.eye(len(positions))[None,:,:]*(1e-3*power+1e-12)[:,None,None]
    direction = np.array([np.sin(np.deg2rad(angle)),np.cos(np.deg2rad(angle)),0])
    advance = (positions-positions[:1])@direction / 343
    steering = np.exp(2j*np.pi*frequencies[:,None]*advance)
    unscaled = np.linalg.solve(covariance,steering[:,:,None])[:,:,0]
    weights = unscaled / np.einsum('fc,fc->f',steering.conj(),unscaled)[:,None]
    out = np.einsum('fc,fct->ft',weights.conj(),spectra)
    _, wave = signal.istft(out,fs=8000,nperseg=256,noverlap=192)
    return wave[:mixture.shape[-1]]


@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    cfg = s.read(s.CFG)
    net = f.net.Net(**cfg['model_params']).cpu().eval()
    path = f.OUT.parent/'matched-supervision/single/levels/checkpoint.pt'
    state = torch.load(path,map_location='cpu',weights_only=False)
    assert state['global_step']==3400
    net.load_state_dict(state['model'])
    data = f.scene_table('validation',s.read(s.HERE/'preflight.json'))
    prior = s.read(here.parent/'resolution-20261207/spatex-crossed-scenes/dev_room-dev_speech.json')
    result = []
    for index,scene in enumerate(data):
        batch, images = f.batch(scene,0,0,True,False)
        mix,_,en,cue,mask,xyz,_ = ds.unpack_batch(batch,'cpu')
        assert net.cue_mode=='doa_only'
        base = net(mix,None,en,torch.zeros_like(cue),mic_mask=mask,mic_xyz=xyz)[0,0].double().numpy()
        x = mix[0,mask[0].bool()].double().numpy()
        projected = base * (base@x[0]) / max(base@base,1e-12)
        candidates = [projected,x[0]-projected]
        outputs = []
        for angle in prior['origins'][index]['actual_azimuths'][:2]:
            ref = directional_reference(x,xyz[0,mask[0].bool()].double().numpy(),angle)
            idx = np.argmax([abs(ref@a) / max(np.linalg.norm(a),1e-12) for a in candidates])
            outputs.append((int(idx),candidates[idx],ref))
        targets = images[:,0].double().numpy()
        row = dict(scene=index,quiet=int(np.mean(targets[:2]**2,axis=1).argmin()),
                   assigned=[choice for choice,_,_ in outputs])
        for label,pos in [('modified',1),('steering_only',2)]:
            scores = [[f.si_snr(out[pos],target) for target in targets] for out in outputs]
            assert np.isfinite(scores).all()
            row[label] = np.argmax(scores,axis=1).tolist()
            row[label+'_target_si_snr'] = [scores[k][k] for k in (0,1)]
        result.append(row)
    report = dict(fixed_sha256=s.sha(path),panel='16 natural development scenes, all source images scored',rows=result)
    for name in ['modified','steering_only']:
        report[name] = dict(joint=sum(row[name]==[0,1] for row in result),
                            quiet=sum(row[name][row['quiet']]==row['quiet'] for row in result))
    s.dump(here/'spatex-residual.json',report)


if __name__=='__main__':
    main()
