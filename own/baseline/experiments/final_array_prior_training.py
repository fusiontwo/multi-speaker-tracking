"""Independent EDM loss oracle, current-loader counterexample and optimizer/EMA restart check."""
import argparse
from copy import deepcopy
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import sys
import subprocess
import re

import numpy as np
import soundfile as sf
from tempfile import TemporaryDirectory
from types import ModuleType


from omegaconf import OmegaConf
import torch

from baselines.arraydps.train_prior import load_learner, VENDOR


class Probe(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor(.15))

    def forward(self, x, embedding):
        return self.scale * x + .01 * embedding


def verify(tmp):
    sys.path.insert(0, str(VENDOR))
    native_spec = spec_from_file_location('native_learner', VENDOR/'src/learner.py')
    native = module_from_spec(native_spec)
    # The optional logger is never invoked. Import the unedited learner without network access.
    sys.modules['wandb'] = ModuleType('wandb')
    try:
        native_spec.loader.exec_module(native)
    finally:
        del sys.modules['wandb']
    compatible = load_learner(tmp)
    args = OmegaConf.load(VENDOR/'conf/conf_libritts_unet1d_attention_8k.yaml')
    args.restore = False
    wave = .04 * torch.sin(torch.arange(192).reshape(2,96) * .18)
    def create(cls, directory):
        return cls(str(tmp/directory), Probe(), iter(torch.utils.data.DataLoader(wave, batch_size=2)), args, log=False)
    direct = create(native.Learner, 'native')
    try:
        direct.get_data_batch()
    except AttributeError as exc:
        iterator_error = str(exc)
    else:
        raise AssertionError('Expected native iterator counterexample')
    legacy = deepcopy(direct.state_dict())
    legacy['ema_weights'] = [torch.tensor(.7)]
    torch.save(legacy, tmp/'native/weights-0.pt')
    args.restore = True
    direct = create(native.Learner, 'native')
    resumed = create(compatible, 'native')
    assert float(direct.ema_weights[0]) == float(direct.model.scale)
    assert float(resumed.ema_weights[0]) == float(legacy['ema_weights'][0]) and resumed.step == 1
    args.restore = False
    learner = create(compatible, 'new')
    sigma = torch.tensor([.02,.31])[:,None]
    learner.diff_parameters.sample_ptrain_alt = lambda n: sigma[:,0].numpy()
    torch.manual_seed(537)
    noisy = wave + torch.randn_like(wave)*sigma
    s = args.diffusion_parameters.sigma_data
    var = sigma.square() + s*s
    scale = learner.model.scale.detach().clone().requires_grad_()
    estimate = scale*noisy/var.sqrt() + .01*sigma.log()/4
    clean = s*s/var*noisy + sigma*s/var.sqrt()*estimate
    oracle = ((clean-wave).square()*var/(sigma*s).square()).mean()
    expected_grad, = torch.autograd.grad(oracle, scale)
    gradients=[]
    learner.model.scale.register_hook(lambda g: gradients.append(g.detach().clone()))
    torch.manual_seed(537)
    actual, _, _ = learner.train_step()
    torch.testing.assert_close(oracle, actual)
    torch.testing.assert_close(expected_grad, gradients[0])
    expected_ema = args.ema_rate*scale.detach() + (1-args.ema_rate)*learner.model.scale.detach()
    torch.testing.assert_close(expected_ema, learner.ema_weights[0])
    learner.save_to_checkpoint()
    args.restore = True
    recovered = create(compatible, 'new')
    assert recovered.step == 1 and torch.equal(recovered.model.scale,learner.model.scale)
    assert torch.equal(recovered.ema_weights[0],learner.ema_weights[0])
    assert recovered.scheduler.state_dict() == learner.scheduler.state_dict()
    a = recovered.optimizer.state_dict()
    b = learner.optimizer.state_dict()
    assert a['param_groups'] == b['param_groups']
    for key, value in b['state'][0].items():
        assert torch.equal(a['state'][0][key], value)
    return dict(torch=torch.__version__, native_iterator_failure=iterator_error,
                ema_checkpoint=float(legacy['ema_weights'][0]), native_ema_after_restore=float(direct.ema_weights[0]),
                fixed_ema_after_restore=float(resumed.ema_weights[0]), loss=float(actual.detach()),
                independent_loss_abs=float((actual-oracle).detach().abs()),
                unclipped_gradient_abs=float((expected_grad-gradients[0]).abs()),
                ema_update_abs=float((expected_ema-learner.ema_weights[0]).abs()),
                new_checkpoint_restored_exact=['model','EMA','Adam moments','scheduler','completed updates'],
                scope='One CPU optimizer step on an analytic two-example fixture with a one-parameter network. No published weights updated.')


def cli_step(tmp):
    # Two short analytic WAVs in the released torchaudio folder format. No real training examples used.
    for j, subset in enumerate(['train-clean-100', 'train-clean-360']):
        base = tmp/'LibriTTS'/subset/'1'/'1'/'1_1_1_1'
        base.parent.mkdir(parents=True)
        wave = .06*np.sin(np.arange(24576)*(j+1)*.021)
        sf.write(base.with_suffix('.wav'), wave, 24000)
        for suffix in ['.original.txt', '.normalized.txt']:
            base.with_suffix(suffix).write_text('fixture')
    launcher = ('import numpy as np,random,torch,runpy; np.random.seed(22); random.seed(22); '
                'torch.manual_seed(22); runpy.run_module("baselines.arraydps.train_prior",run_name="__main__")')
    args = [sys.executable, '-c', launcher, f'dataset.root={tmp}', f'model_dir={tmp}/model',
            f'hydra.run.dir={tmp}/hydra', 'num_workers=0', 'log=false', 'sample_interval=1',
            'batch_size=1', 'dataset.audio_len=8192', 'dataset.min_audio_len=8192', '+max_updates=1']
    log = subprocess.run(args, text=True, stdout=subprocess.PIPE, check=True).stdout
    loss = re.search(r'Step:\s+1\s*, Loss:\s+([.0-9eE+-]+)', log)
    assert loss and np.isfinite(float(loss.group(1))), log
    return dict(config='conf_libritts_unet1d_attention_8k',architecture='release UNet1d, initialized randomly',
                sample_rate=8000,training_samples=8192,batch_size=1,updates=1,loss=float(loss.group(1)),
                training_files='two analytic 24 kHz fixture WAVs',seed=22,autonomous_stop=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    with TemporaryDirectory() as directory:
        result = verify(Path(directory))
        result['registered_cli'] = cli_step(Path(directory))
        args.output.write_text(json.dumps(result, indent=2)+'\n')
