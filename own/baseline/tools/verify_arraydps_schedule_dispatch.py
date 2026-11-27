"""Test a sampler dispatch change while retaining the original device schedule, noise calls and weights."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from types import MethodType

import numpy as np
import soundfile as sf
import torch
from omegaconf import OmegaConf

BASE = Path(__file__).resolve().parents[1]
ROOT = (BASE/'.artifacts').resolve()
INPUTS = BASE/'evidence/inputs'
sys.path.insert(0,str(BASE/'recipes'))
from arraydps_spatial import SRC, VE_Sde_Elucidating, build_sampler, run
from arraydps_step_timing import measure_steps


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def branch_control(reference,device):
    cfg=OmegaConf.load(SRC/'conf/conf_libritts_unet1d_attention_8k.yaml').diffusion_parameters
    cfg.sigma_min,cfg.sigma_max,cfg.ro,cfg.Schurn=(reference[k] for k in ('sigma_min','sigma_max','rho','churn'))
    sde=VE_Sde_Elucidating(cfg,cfg.sigma_data)
    schedule=sde.create_schedule(reference['steps']).to(device)
    gamma=sde.get_gamma(schedule)
    zeros=(gamma[:-1]==0).tolist()
    terminal=(schedule[1:]==0).tolist()
    assert len(zeros)==len(terminal)==400 and terminal==[False]*399+[True]
    assert all(bool(gamma[i]==0)==z and bool(schedule[i+1]==0)==end for i,(z,end) in enumerate(zip(zeros,terminal)))
    return dict(steps=len(zeros),noise_draw_indices=[i for i,z in enumerate(zeros) if not z],
                euler_only_indices=[i for i,z in enumerate(terminal) if z],
                schedule_sha256=hashlib.sha256(schedule.cpu().numpy().tobytes()).hexdigest(),
                gamma_sha256=hashlib.sha256(gamma.cpu().numpy().tobytes()).hexdigest(),
                prior_scalar_reads_for_checked_schedule=400+400+1,candidate_boolean_list_transfers=2)


def main(full):
    original=ROOT/'outputs/arraydps-table4-independent/0000/trial0'
    receipt=read(original/'recordings.json')
    patch=BASE/'patches/arraydps-host-schedule.patch'
    path=Path('src/sampler_spatial_v1_reverb_iva_8kHz.py')
    mix=Path(receipt['mixture'])
    assert sha(mix)==receipt['mixture_sha256'] and sha(SRC/path)==receipt['sampler_sha256']
    assert sha(SRC/'src/sde.py')==receipt['sde_sha256'] and receipt['seed']==1200200000
    assert receipt['steps']==400 and receipt['channels']==[1,2] and receipt['frames']==35269
    assert receipt['source_commit']==read(BASE/'locks/sources.json')['arraydps']['commit']
    torch.set_num_threads(1)
    with TemporaryDirectory() as temp:
        target=Path(temp)/path
        target.parent.mkdir()
        shutil.copyfile(SRC/path,target)
        subprocess.run(['patch','--batch','-p1','-i',patch],cwd=temp,check=True,stdout=subprocess.PIPE)
        report=dict(source_commit=receipt['source_commit'],sampler_sha256=sha(SRC/path),patch_sha256=sha(patch),
                    candidate_source_sha256=sha(target),canonical_receipt_sha256=sha(original/'recordings.json'),
                    device='cuda' if full else 'cpu',branch_control=branch_control(receipt,'cuda' if full else 'cpu'))
        if full:
            cpu=read(INPUTS/'arraydps-host-schedule-cpu.json')
            assert cpu['patch_sha256']==sha(patch) and cpu['branch_control']==report['branch_control']
            spec=importlib.util.spec_from_file_location('candidate_arraydps',target)
            module=importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            device=torch.device('cuda')
            assert Path(sys.executable)==Path(receipt['executable']) and str(torch.__version__)==receipt['torch_version']
            audio,rate=sf.read(mix,dtype='float32',always_2d=True)
            assert rate==8000 and len(audio)==receipt['frames']
            sampler=build_sampler(2,2,400,device)
            sampler.separate=MethodType(module.Sampler.separate,sampler)
            torch.cuda.reset_peak_memory_stats()
            started=time.monotonic()
            with measure_steps(sampler) as profile:
                actual,snr=run(sampler,audio[:,:2],2,device,receipt['seed'])
            elapsed=time.monotonic()-started
            with np.load(original/'reference_channel.npz',allow_pickle=False) as archive:
                expected=archive['estimates']
            assert actual.shape==expected.shape and hashlib.sha256(expected.tobytes()).hexdigest()==receipt['estimates_sha256']
            dest=ROOT/'outputs/arraydps-table4-schedule-dispatch-control'
            dest.mkdir(exist_ok=False)
            np.savez_compressed(dest/'reference_channel.npz',estimates=actual)
            (dest/'step-profile.json').write_text(json.dumps(profile,indent=2)+'\n')
            identical=np.array_equal(actual,expected) and snr==receipt['reconstruction_snr']
            report.update(frames=len(audio),seed=receipt['seed'],mixture_sha256=sha(mix),check='Exact full-waveform values and reconstruction SNR',
                          canonical_estimates_sha256=receipt['estimates_sha256'],candidate_estimates_sha256=hashlib.sha256(actual.tobytes()).hexdigest(),
                          waveform_elements=actual.size,different=int(np.count_nonzero(actual!=expected)),
                          max_abs_difference=float(np.max(np.abs(actual-expected))),reference_snr=receipt['reconstruction_snr'],
                          candidate_snr=snr,accepted_on_this_recording=bool(identical),
                          wall_seconds=[receipt['inference_seconds'],elapsed],
                          cuda_event_sum_seconds=[sum(read(original/'step-profile.json')['cuda_stream_ms'])/1000,sum(profile['cuda_stream_ms'])/1000],
                          candidate_peak_allocated=torch.cuda.max_memory_allocated(),candidate_output_sha256=sha(dest/'reference_channel.npz'),
                          step_profile_sha256=sha(dest/'step-profile.json'))
        outfile=INPUTS/('arraydps-host-schedule-'+report['device']+'.json')
        outfile.write_text(json.dumps(report,indent=2)+'\n')
        print(outfile,report.get('accepted_on_this_recording'),report.get('wall_seconds'),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--full',action='store_true')
    main(parser.parse_args().full)
