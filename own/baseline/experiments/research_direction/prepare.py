"""Extract only the frozen SC-enrolled NSD component for the four calibration meetings."""
import subprocess
import tempfile

import kaldiio
import numpy as np
import torch
from baselines.mca_dcf_ds.upstream import load_predecessor_nsd
from experiments import notsofar_precursor as native
from experiments.research_direction.common import AUDIT, MC, digest, plan, read, recording, save, sessions
from pathlib import Path


def main():
    torch.set_num_threads(2)
    torch.manual_seed(2026)
    manifest = sessions()
    weight = MC/'selected.pt'
    sha = digest(weight)
    assert sha == next(x['sha256'] for x in read(AUDIT)['registered'] if x['model']=='MCA-DCF-DS')
    model, _ = load_predecessor_nsd(native.PARENT)
    model.load_state_dict(torch.load(weight, weights_only=True, mmap=True, map_location='cpu')['nsd'], strict=True)
    model.eval()
    with kaldiio.ReadHelper('ark:'+native.BANK) as source:
        bank = np.stack([v for _, v in source]).reshape(-1,100)
    for sid, name, dst in plan()[:4]:
        rec = recording(manifest[sid],name)
        hashes = [digest(p) for p in rec['audio_paths']]
        if dst.exists():
            prior = read(dst)
            assert prior['inputs'] == hashes and prior['model'] == sha
            continue
        with tempfile.TemporaryDirectory(dir='/dev/shm') as scratch:
            work = Path(scratch)
            cached = native.OUT/'dev'/sid/name
            prior = cached/'sc_prior.json'
            if prior.is_file():
                receipt = read(cached/'complete.json')
                assert receipt['source_sha256'] == hashes[0] and digest(prior)==receipt['files']['sc_prior.json']
            else:
                save(work/'plan.json',[dict(dataset='notsofar', session=sid, recording=name, audio_path=rec['audio_paths'][0],
                                            channel=0, sample_rate=16000, duration=rec['duration'])])
                subprocess.run(['.venv/bin/python','-m','baselines.mca_dcf_ds.initial_clustering','--input',str(work/'plan.json'),
                                '--output',str(work/'sc')],check=True)
                prior = work/'sc/000/prior.json'
            front = work/'front'
            subprocess.run(['.venv/bin/python','-m','baselines.mca_dcf_ds.kaldi_features','--dataset','notsofar','--session',sid,
                            '--recording',name,'--prior',str(prior),'--output',str(front),'--fbank-frame-shift-ms','10'],check=True)
            _, segments, _, _ = native.infer(front,model,bank)
        save(dst, dict(segments=segments, model=sha, inputs=hashes, session=sid, native_recording=name))
        print(sid, flush=True)


if __name__=='__main__':
    main()
