"""Run the pinned author separate.py, including its own EMA loader and postfilter."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType
from unittest.mock import patch
from hashlib import sha256
import runpy
import shlex
import sys
import numpy as np
import soundfile as sf
import torch
from experiments.independent_paths import AUDIT
from evaluation.io import digest

def main():
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--mode",choices=["native","eval","frozen","eval_frozen"],default="native")
    parser.add_argument('--compare-legacy',action='store_true')
    parser.add_argument("--probe",action="store_true")
    opt=parser.parse_args()
    base=Path.cwd();repo=(base/'vendor/arraydps').resolve()
    scene=(AUDIT/'arraydps/scene0').resolve()
    adapter=scene/('adapter' if opt.compare_legacy else 'release_adapter')
    sys.path.insert(0,str(repo))
    os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.set_num_threads(4)
    from src import FCP
    from src.utils import setup
    from importlib import import_module
    with patch.object(FCP,'FCP_V2',None,create=True):
        sampler=import_module('src.sampler_spatial_v1_reverb_iva_8kHz').Sampler
    audio,sr=sf.read(scene/'input.wav',dtype='float32',always_2d=True)
    assert sr==8000
    truth=np.load(scene/'truth.npz')['ref']
    class SingleScene:
        def __init__(self,smswsj_dir,sample_rate,num_channels):
            assert sample_rate==sr and num_channels==audio.shape[1]
        def __iter__(self):
            torch.manual_seed(2026)
            # Only first-mic early+late is used by the upstream scoring line.
            ref=torch.from_numpy(truth[:,None].astype('float32'))
            yield torch.from_numpy(audio.T.copy()),ref,torch.zeros_like(ref)
    dataset=ModuleType('src.dataset_sms_wsj');dataset.SMSWSJDataset=SingleScene
    scores=[];images=[];probe={}
    def checksum(value):
        return sha256(value.detach().contiguous().cpu().numpy().tobytes()).hexdigest()
    class ProbeComplete(Exception):
        pass
    original_loader=setup.load_ema_weights
    def restored(*args,**kw):
        network=original_loader(*args,**kw)
        if opt.mode in ('eval','eval_frozen'):network.eval()
        if opt.mode in ('frozen','eval_frozen'):network.requires_grad_(False)
        return network
    original_score=sampler.get_score_rec_guidance;original_fcp=FCP.FCP_V1.forward
    def trace_score(self,x,y,t_i,step,G_conj=None):
        if not probe:
            probe.update(x=checksum(x),y=checksum(y),G=checksum(G_conj) if G_conj is not None else None,t=float(t_i))
        result=original_score(self,x,y,t_i,step,G_conj)
        if opt.probe:
            probe['score']=checksum(result)
            raise ProbeComplete
        if step in (0,99,100,199,200,399):
            scores.append([int(step),sha256(result.detach().contiguous().cpu().numpy().tobytes()).hexdigest()])
        return result
    def trace_fcp(self,ref_channel,mixture,G_conj=None):
        result=original_fcp(self,ref_channel,mixture,G_conj)
        if ref_channel.size(-1)==len(audio):images.append(result[1][0,:,0].detach().cpu().numpy())
        return result
    block=(repo/'README.md').read_text().split('python separate.py',1)[1].split('```')[0]
    args=shlex.split(block.replace('\\\n',' '))
    ck=(base/'checkpoints/arraydps/model_ckpt.pt').resolve()
    with TemporaryDirectory(dir='/dev/shm',prefix='array-official-cli-') as tmp:
        for k,v in [('--config_path',str(repo/'conf/conf_libritts_unet1d_attention_8k.yaml')),('--checkpoint',str(ck)),('--save_dir',tmp+'/outputs'),
                    ('--root_dir',str(scene)),('--max_trials','1'),('--max_trials2','1'),('--max_trials3','1')]:
            args[args.index(k)+1]=v
        cli=[str(repo/'separate.py'),*args]
        os.chdir(tmp)
        try:
            with patch.object(setup,"load_ema_weights",restored),patch.dict(sys.modules,{'src.dataset_sms_wsj':dataset}),patch.object(sys,'argv',cli),patch.object(sampler,'get_score_rec_guidance',trace_score),patch.object(FCP.FCP_V1,'forward',trace_fcp):
                runpy.run_path(cli[0],run_name='__main__')
            outputs=sorted(Path(tmp).rglob('trial_0/s*.wav'))
            assert len(outputs)==2 and len(images)==1
            errors=[];legacy_errors=[]
            for k,wav in enumerate(outputs):
                v=sf.read(wav)[0];ref=sf.read(adapter/f'trial0_virtual_s{k}.wav')[0]
                errors.append(float(np.abs(v-np.clip(ref,-1,1)).max()))
                old=sf.read(scene/f'adapter/trial0_virtual_s{k}.wav')[0]
                legacy_errors.append(float(np.abs(v-np.clip(old,-1,1)).max()))
        except ProbeComplete:
            (scene/f'release_probe_{opt.mode}.json').write_text(json.dumps(probe,indent=2))
            return
        finally:os.chdir(base)
    expected=json.loads((adapter/'intermediates.json').read_text())
    target=np.stack([sf.read(adapter/f'trial0_reference_s{k}.wav')[0] for k in range(2)])
    result=dict(author_cli=digest(repo/'separate.py'),author_loader=digest(Path(setup.__file__)),argv=cli,
        reference_image_max_abs=float(abs(images[0]-target).max()),virtual_pcm_saver_max_abs=errors,
        score_digests_match=scores==expected,scores=scores,weights=digest(ck),mode=opt.mode,probe=probe,
        overrides='Registered synthetic input instead of SMS-WSJ file reader, fixed single trial, deterministic backend and same seed. Native save serializes PCM16.')
    (scene/('release_cli_legacy_comparison.json' if opt.compare_legacy else 'release_cli.json' if opt.mode=='native' else 'release_cli_'+opt.mode+'.json')).write_text(json.dumps(result,indent=2))
    if opt.mode=='native' and not opt.compare_legacy:
        old_scores=json.loads((scene/'adapter/intermediates.json').read_text())
        old_images=np.stack([sf.read(scene/f'adapter/trial0_reference_s{k}.wav')[0] for k in range(2)])
        before=dict(reference_image_max_abs=float(abs(images[0]-old_images).max()),
                    virtual_pcm_saver_max_abs=legacy_errors,matching_scores=sum(a==b for a,b in zip(scores,old_scores,strict=True)))
        assert before['reference_image_max_abs']>1e-4 and before['matching_scores']<len(scores)
        (scene/'release_pair.json').write_text(json.dumps(dict(legacy=before,corrected=result),indent=2))
    if opt.compare_legacy:
        assert not result['score_digests_match'] and result['reference_image_max_abs']>1e-4
        return
    assert result['score_digests_match'] and len(scores)==11 and result['reference_image_max_abs']==0 and max(errors)<=1/32768.
if __name__=='__main__':main()
