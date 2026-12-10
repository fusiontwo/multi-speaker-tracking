"""Locate a powerset decision affected by the two independently rendered official SoX inputs."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from pyannote.audio.core.task import Problem, Resolution, Specifications
import toml
import torch
import torchaudio
from diarizen.pipelines.inference import DiariZenPipeline

BASE = Path(__file__).resolve().parents[1]
ROOT = (BASE/'.artifacts').resolve()
OUT = ROOT/'outputs'
UID = 'L_R004S02C01'


def batch_for(wave, inference, chunk, sample_rate):
    window = inference.model.audio.get_num_samples(inference.duration)
    step = round(inference.step*sample_rate)
    chunks = wave.unfold(1,window,step).transpose(0,1)
    if chunk==len(chunks):
        tail = wave[:,chunk*step:]
        return torch.nn.functional.pad(tail,(0,window-tail.shape[-1])).unsqueeze(0), 0
    start = chunk//inference.batch_size*inference.batch_size
    return chunks[start:start+inference.batch_size], chunk-start


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=('diarizen', 'diarizen-v2'), default='diarizen')
    parser.add_argument('--first-chunk', action='store_true',
                        help='Inspect the first complete chunk in its native batch, without a full-meeting trace.')
    args = parser.parse_args()
    assert not torch.cuda.is_available()
    torch.set_num_threads(2)
    cross = OUT/(args.model+'-sox-crossover-cpu')
    roles = [('primary',args.model+'-aishell4-sox'),('repeat',args.model+'-independent-aishell4')]
    decisions = []
    chunk = 0
    if not args.first_chunk:
        for role, _ in roles:
            with np.load(cross/role/'segmentation.npz') as store:
                decisions.append(store['data'])
        assert decisions[0].shape==decisions[1].shape
        changed = np.any(decisions[0]!=decisions[1],axis=-1)
        if changed.any():
            chunk = int(np.argwhere(changed)[0, 0])
    checkpoint = ROOT/'models'/args.model
    cfg = toml.load(checkpoint/'config.toml')
    cfg['inference']['args']['batch_size'] = 4
    with torch.serialization.safe_globals([Problem, Resolution, Specifications, torch.torch_version.TorchVersion]):
        pipe = DiariZenPipeline(checkpoint,str(ROOT/'models/embedding/pytorch_model.bin'),config_parse=cfg)
    inf = pipe._segmentation
    captures = []
    handle = inf.model.classifier.register_forward_hook(lambda module, inputs, output: captures.append(output.detach().cpu().numpy().copy()))
    records, logits, hard_decisions = [], [], []
    for i,(role,name) in enumerate(roles):
        audio = OUT/name/(UID+'.flac')
        num_frames = -1
        if args.first_chunk:
            sr = inf.model.audio.sample_rate
            num_frames = inf.model.audio.get_num_samples(inf.duration) + (inf.batch_size-1)*round(inf.step*sr)
        wave,sr = torchaudio.load(str(audio), num_frames=num_frames)
        assert wave.shape[0]==1 and sr==16000
        batch, within = batch_for(wave,inf,chunk,sr)
        hard = inf.infer(batch,soft=False)
        if decisions:
            np.testing.assert_array_equal(hard[within],decisions[i][chunk])
        assert len(captures)==i+1
        values = captures[i][within]
        records.append(dict(role=role,render_sha256=hashlib.sha256(audio.read_bytes()).hexdigest(),
                            batch_shape=list(batch.shape),batch_index=within,
                            logits_sha256=hashlib.sha256(values.tobytes()).hexdigest()))
        logits.append(values)
        hard_decisions.append(hard[within])
    handle.remove()
    changed_frames = np.flatnonzero(np.any(hard_decisions[0] != hard_decisions[1], axis=-1))
    frame = int(changed_frames[0]) if len(changed_frames) else 0
    for row, values, hard in zip(records, logits, hard_decisions, strict=True):
        at = values[frame]
        best, second = np.argsort(at)[-2:][::-1]
        row.update(frame_logits=at.tolist(),winner=int(best),runner_up=int(second),
                   winner_margin=float(at[best]-at[second]),active_labels=hard[frame].tolist())
    if len(changed_frames):
        assert records[0]['winner']!=records[1]['winner']
    result = dict(uid=UID,device='cpu',torch_version=torch.__version__,chunk=chunk,frame=frame,
                  chunk_start_seconds=chunk*inf.step,chunk_max_abs_logit_change=float(np.abs(logits[0]-logits[1]).max()),
                  records=records)
    if args.first_chunk:
        result.update(model=args.model, first_chunk_changed_frames=len(changed_frames),
                      first_chunk_frames=len(hard_decisions[0]))
    else:
        result.update(whole_file_changed_chunk_frames=int(changed.sum()), comparable_chunk_frames=changed.size)
    suffix = '-sox-powerset-first-chunk.json' if args.first_chunk else '-sox-powerset.json'
    (BASE/'evidence/inputs'/(args.model+suffix)).write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result),flush=True)


if __name__=='__main__':
    main()
