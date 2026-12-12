"""Run the authors' two/three-speaker posterior sampler on a multichannel 8 kHz waveform."""
import argparse
from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import sys
import time

import numpy as np
from omegaconf import OmegaConf
import soundfile as sf
import torch

ROOT = (Path(__file__).resolve().parents[1] / '.artifacts').resolve()
RELEASE_README = '--release-readme' in sys.argv
RELEASE_GUIDANCE = '--release-guidance' in sys.argv or RELEASE_README
SRC = ROOT / 'src' / ('arraydps-paper' if RELEASE_GUIDANCE else 'arraydps-equations')
sys.path.insert(0, str(SRC))
from src.models.unet_wav import UNet1d
from src.sampler_spatial_v1_reverb_iva_8kHz import Sampler
from src.sde import VE_Sde_Elucidating
from src.utils.setup import load_ema_weights


def build_sampler(speakers, channels, steps, device):
    cfg = OmegaConf.load(SRC / 'conf/conf_libritts_unet1d_attention_8k.yaml')
    cfg.inference.T = steps
    d = cfg.diffusion_parameters
    # Appendix C.3, including the churn value omitted by the release's command-line wiring.
    d.sigma_min, d.sigma_max, d.ro, d.Schurn = 1e-6, 0.8, 10, 30
    hop, reference_weight, snr_threshold = 64, 1.3, float('inf')
    if RELEASE_README:
        # Parse the documented invocation. separate.py takes sigma_min from argparse
        # and never copies its --schurn into the SDE, so that value comes from YAML.
        command = re.search(r'```bash\s*\n(python separate\.py .*?)\n```', (SRC/'README.md').read_text(), re.S)[1]
        words = shlex.split(command.replace('\\\n', ' '))
        options = dict(zip(words[2::2], words[3::2], strict=True))
        script = (SRC/'separate.py').read_text()
        d.sigma_min = float(re.search(r"add_argument\('--sigma_min', type=float, default=([0-9.]+)",script)[1])
        d.sigma_max, d.ro = float(options['--sigma_max']), float(options['--rho'])
        d.Schurn = OmegaConf.load(SRC/'conf/conf_libritts_unet1d_attention_8k.yaml').diffusion_parameters.Schurn
        hop = int(options['--hop_length'])
        reference_weight = float(options['--ref_loss_weight'])
        snr_threshold = float(options['--ref_loss_snr_threshold'])
        assert (int(options['--num_steps']), int(options['--warm_initialization_rescale'])) == (400,1)
    assert (d.sigma_data, d.Snoise, d.Stmin, d.Stmax) == (0.057, 1, 0, 50)
    model = UNet1d(cfg.unet_wav, torch.device('cpu'))
    model = load_ema_weights(model, str(ROOT / 'models/arraydps/model_ckpt.pt')).eval().to(device)
    return Sampler(model, VE_Sde_Elucidating(d, d.sigma_data), cfg, xi=2.0, order=2, n_fft=512,
                   hop_length=hop, win_length=512, lambda_reg=0.002, n_frames_past=13, n_frames_future=0,
                   fcp_epsilon=0.001, n_spks=speakers, n_ch=channels, use_warm_initialization=True,
                   warm_initialization_rescale=RELEASE_GUIDANCE, warm_initialization_sigma=0.057, initialized_filter_step=100,
                   ref_loss_weight=reference_weight, ref_loss_snr_threshold=snr_threshold, ref_loss_max_step=200)


def run(sampler, audio, speakers, device, seed):
    torch.manual_seed(seed)
    source = torch.as_tensor(audio.T.copy(), dtype=torch.float32, device=device).unsqueeze(0)
    length = source.shape[-1]
    padded = torch.nn.functional.pad(source, (0, (1 << (length - 1).bit_length()) - length))
    virtual = sampler.separate(padded, speakers, device)[..., :length].reshape(1, speakers, length)
    with torch.no_grad():
        _, images = sampler.spatialization(virtual, source)
        channel_one = images[0, :, 0, :].detach().cpu().numpy()
        likelihood = sampler.spatialization.calc_snr(source[0, 0], images[0, :, 0].sum(0)).item()
    assert np.isfinite(channel_one).all() and np.isfinite(likelihood)
    return channel_one, likelihood


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mixture', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--device', choices=('cuda', 'cpu'), required=True)
    parser.add_argument('--channels', type=int, nargs='+', default=[1, 2, 3, 4])
    parser.add_argument('--speakers', choices=(2, 3), type=int, default=2)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--smoke', action='store_true', help='Use the first 8192 frames and two diffusion steps for runtime testing.')
    parser.add_argument('--profile-steps',action='store_true',help='Record one CUDA-stream interval and host time per official sampling step.')
    variant = parser.add_mutually_exclusive_group()
    variant.add_argument('--release-guidance', action='store_true', help='Diagnose the released combined-gradient rule with the paper numeric settings.')
    variant.add_argument('--release-readme', action='store_true', help='Diagnose the published SMS-WSJ README configuration on the supplied observation.')
    parser.add_argument('--cuda-memory-fraction', type=float, help='Optional limit on the CUDA caching allocator.')
    parser.add_argument('--deterministic-control', action='store_true',help='Diagnose fixed-seed CUDA variability with deterministic kernels.')
    parser.add_argument('--profile-operators',action='store_true',
                        help='Observe host operator time at steps 0, 100, 200 and 399 of a full 400-step trial.')
    args = parser.parse_args()
    if args.deterministic_control:
        assert args.device=='cuda' and os.environ.get('CUBLAS_WORKSPACE_CONFIG')==':4096:8'
        torch.use_deterministic_algorithms(True)
    if args.cuda_memory_fraction is not None:
        assert args.device == 'cuda' and 0 < args.cuda_memory_fraction <= 1
        torch.cuda.set_per_process_memory_fraction(args.cuda_memory_fraction)
    if args.output.exists():
        raise FileExistsError(args.output)
    audio, sr = sf.read(str(args.mixture), dtype='float32', always_2d=True)
    assert sr == 8000 and len(set(args.channels)) == len(args.channels) and min(args.channels) >= 1
    audio = audio[:, np.asarray(args.channels) - 1]
    steps = 2 if args.smoke else 400
    if args.smoke:
        audio = audio[:8192]
    device = torch.device(args.device)
    sampler = build_sampler(args.speakers, len(args.channels), steps, device)
    started = time.monotonic()
    timing=nullcontext()
    if args.profile_steps or args.profile_operators:
        from arraydps_step_timing import measure_steps
        assert device.type=='cuda'
        if args.profile_operators and steps!=400:
            parser.error('Operator measurements require the 400-step schedule.')
        timing=measure_steps(sampler,(0,100,200,399) if args.profile_operators else ())
    with timing as profile:
        result, likelihood = run(sampler, audio, args.speakers, device, args.seed)
    if device.type == 'cuda':
        torch.cuda.synchronize()
    inference_seconds = time.monotonic() - started
    args.output.mkdir(parents=True)
    if profile is not None:
        profile.update(seed=args.seed,mixture_sha256=hashlib.sha256(args.mixture.read_bytes()).hexdigest(),
                       estimates_sha256=hashlib.sha256(result.tobytes()).hexdigest())
        (args.output/'step-profile.json').write_text(json.dumps(profile,indent=2)+'\n')
    np.savez_compressed(args.output / 'reference_channel.npz', estimates=result)
    cfg_path = SRC / 'conf/conf_libritts_unet1d_attention_8k.yaml'
    row = dict(guidance='release combined gradient' if RELEASE_GUIDANCE else 'paper C.2 equations 57 and 58',
               release_readme=RELEASE_README, reference_snr_gate=sampler.ref_loss_snr_threshold if np.isfinite(sampler.ref_loss_snr_threshold) else None,
               sde_sha256=hashlib.sha256((SRC/'src/sde.py').read_bytes()).hexdigest(),
               iva_rescale=bool(sampler.warm_initialization_rescale),
               sampler_sha256=hashlib.sha256((SRC/'src/sampler_spatial_v1_reverb_iva_8kHz.py').read_bytes()).hexdigest(),
               yaml_sha256=hashlib.sha256(cfg_path.read_bytes()).hexdigest(),
               recipe_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               executable=sys.executable, sample_rate=sr, sigma_min=sampler.diff_params.sigma_min,
               sigma_max=sampler.diff_params.sigma_max, rho=sampler.diff_params.ro, churn=sampler.diff_params.Schurn,
               hop_length=sampler.spatialization.hop_length, ref_guidance=sampler.ref_loss_weight,
               ref_guidance_steps=sampler.ref_loss_max_step, initialized_filter_steps=sampler.initialized_filter_step,
               source_commit='750ac2b7c75458f4ca5bad203dafda528f575e55', mixture=str(args.mixture),
               mixture_sha256=hashlib.sha256(args.mixture.read_bytes()).hexdigest(), analysis_pcm_sha256=hashlib.sha256(audio.tobytes()).hexdigest(),
               channels=args.channels, steps=steps, frames=len(audio), seed=args.seed, device=str(device),
               inference_seconds=inference_seconds, cuda_memory_fraction=args.cuda_memory_fraction,
               peak_cuda_allocated=torch.cuda.max_memory_allocated() if device.type == 'cuda' else None,
               peak_cuda_reserved=torch.cuda.max_memory_reserved() if device.type == 'cuda' else None,
               torch_version=torch.__version__, criterion='mixture reconstruction SNR on channel 1',
               reconstruction_snr=likelihood, estimates_shape=list(result.shape), estimates_sha256=hashlib.sha256(result.tobytes()).hexdigest())
    if args.deterministic_control:
        row.update(deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
                   cublas_workspace_config=os.environ['CUBLAS_WORKSPACE_CONFIG'])
    (args.output / 'recordings.json').write_text(json.dumps(row, indent=2) + '\n')
    print(json.dumps(row), flush=True)


if __name__ == '__main__':
    main()
