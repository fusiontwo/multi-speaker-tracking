"""Trace the cited comparator's supplied source masks through its native target builder."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import torch

base = Path(__file__).resolve().parents[1]
root = (base / '.artifacts').resolve()
repo = root / 'src/gi-doaenet'
revision = 'af865978c783f309fc929f0f2499769a1c5499d5'


def sha(data):
    return hashlib.sha256(data).hexdigest()


def digest_array(array):
    return sha(np.ascontiguousarray(array).tobytes())


def framed(mask):
    # A 512-sample native frame is active at 342 samples; the last hop gets zero padding.
    padded = np.pad(mask, ((0,0), (0,-mask.shape[-1] % 128)))
    sums = np.lib.stride_tricks.sliding_window_view(padded,512,axis=-1)[:,::128].sum(axis=-1)
    return sums >= 342


def checked_bytes(path, oid):
    data = path.read_bytes()
    assert hashlib.sha1(f'blob {len(data)}\0'.encode()+data).hexdigest() == oid, path
    return data


def tensor(x):
    return torch.from_numpy(np.ascontiguousarray(x)).float().unsqueeze(0)


def minimum_forward(model, wave, positions, microphones, source_mask, grid_mask):
    # Select the first release-order 250 ms window with a changed target, using only the two activity arrays.
    for start in range(0,wave.shape[1],4000):
        end = start + 4000
        before, after = source_mask[:,start:end],grid_mask[:,start:end]
        if not np.array_equal(framed(before),framed(after)):
            break
    else:
        raise ValueError('No distinguishing window')
    wave_tensor = tensor(wave[:,start:end])
    coords, pos = tensor(microphones), tensor(positions)
    with torch.inference_mode():
        results = [model(wave_tensor,coords,tensor(v),pos,return_target=True) for v in (before,after)]
    prediction, target = [(first.numpy(),second.numpy()) for first,second in zip(*results,strict=True)]
    assert np.array_equal(*prediction) and not np.array_equal(*target)
    return dict(start_sample=start, samples=end-start, input_f32_sha256=digest_array(wave_tensor.numpy()),
        frame_decisions_changed=int((framed(before)!=framed(after)).sum()),
        output_sha256=[digest_array(v) for v in prediction], target_sha256=[digest_array(v) for v in target],
        target_values_changed=int(np.count_nonzero(target[0]!=target[1])), shape=list(target[0].shape))


def main(pilot):
    torch.set_num_threads(1)
    entries = subprocess.check_output(['git','-C',repo,'ls-tree','-r',revision],text=True).splitlines()
    blobs = {name:info.split()[2] for line in entries for info,name in [line.split('\t',1)]}
    model_files = [name for name in blobs if name.startswith('model/') and name.endswith('.py')]
    weight = 'pretrained/GI_DOAEnet_PM.tar'
    code = {name:sha(checked_bytes(repo/name,blobs[name])) for name in model_files+['inference.py']}
    checkpoint = checked_bytes(repo/weight,blobs[weight])
    sys.path.insert(0,str(repo))
    from model.main import GI_DOAEnet
    model = GI_DOAEnet(MPE_type='PM').eval()
    model.load_state_dict(torch.load(io.BytesIO(checkpoint),map_location='cpu',weights_only=True),strict=True)
    transform = model.STFT
    assert (transform.win_len,transform.stride,transform.vad_threshold) == (512,128,.6666)
    assert torch.all(transform.vad_kernel == 1/512)
    # Check both sides of the threshold and the padded terminal frame through the actual release.
    edge = np.zeros((2,513),dtype=bool)
    edge[0,171:513] = True
    edge[1,172:513] = True
    assert framed(edge).tolist()==[[False,True],[False,False]]
    assert np.array_equal(transform.get_vad_framed(tensor(edge))[0].numpy(),framed(edge))
    reports = {}
    examples = {p for p in blobs if p.startswith('sample_input/') and p.endswith('.pkl')}
    assert examples == {f'sample_input/{n}/{i}.pkl' for n in range(4,13) for i in (0,1)}
    for name in sorted(examples, key=lambda s:tuple(map(int,(s.split('/')[1],Path(s).stem)))):
        if pilot and name!='sample_input/4/1.pkl':
            continue
        data = checked_bytes(repo/name,blobs[name])
        row, = pd.read_pickle(io.BytesIO(data)).to_dict('records')
        mask = np.asarray(row['vad'])
        assert mask.shape==(2,64000) and np.array_equal(mask,mask.astype(bool))
        mask = mask.astype(bool)
        counts = mask.reshape(2,-1,160).sum(axis=2)
        # Majority in each block minimizes the disagreement of any recording-aligned binary 10 ms grid.
        grid = np.repeat(counts>=80,160,axis=1)
        lower_bound = np.minimum(counts,160-counts).sum(axis=1)
        assert np.array_equal(lower_bound,(mask!=grid).sum(axis=1))
        raw = np.asarray(row['input_audio'])
        assert raw.shape == (row['n_channel'],64000) and row['n_spk'] == np.any(mask,axis=1).sum()
        native = transform.get_vad_framed(tensor(mask))[0].numpy().astype(bool)
        projected = transform.get_vad_framed(tensor(grid))[0].numpy().astype(bool)
        assert np.array_equal(native,framed(mask)) and np.array_equal(projected,framed(grid))
        sources = []
        for speaker in range(int(row['n_spk'])):
            switches = np.flatnonzero(mask[speaker,1:]!=mask[speaker,:-1])+1
            sources.append(dict(transitions=switches.tolist(), residues_mod_160=np.unique(switches%160).tolist(),
                                minimum_grid_disagreement_samples=int(lower_bound[speaker])))
        report = dict(git_blob=blobs[name],sha256=sha(data),sources=sources,mask_sha256=digest_array(mask),
                      native_frames=int(native.shape[1]),native_active=native.sum(axis=1).tolist(),
                      native_mask_sha256=digest_array(native), grid_mask_sha256=digest_array(projected),
                      changed_source_frame_decisions=int(np.count_nonzero(native!=projected)))
        if name=='sample_input/4/1.pkl':
            if pilot:
                report['fixed_wave_intervention'] = minimum_forward(model,raw,row['spherical_position'],
                        row['mic_coordinate'],mask,grid)
            else:
                receipt = json.loads((base/'evidence/inputs/phase-comparator-source-masks-pilot.json').read_bytes())
                prior = receipt['examples'][name]
                assert receipt['checkpoint_sha256']==sha(checkpoint) and receipt['code_sha256']==code
                assert all(prior[k]==v for k,v in report.items())
                report['fixed_wave_intervention'] = prior['fixed_wave_intervention']
        reports[name] = report
    result = dict(source=f'https://github.com/BaekMS/GI-DOAEnet/tree/{revision}', commit=revision,
        scope='Native reference-mask control on the comparator demos. PhaseCoder Table 1 masks and utterance IDs remain unidentified.',
        code_sha256=code,checkpoint_sha256=sha(checkpoint),checkpoint_git_blob=blobs[weight],
        boundary_control=dict(length=513,active_samples=[[171,513],[172,513]],expected=framed(edge).tolist()), examples=reports)
    dest = base/'evidence/inputs'/('phase-comparator-source-masks'+('-pilot' if pilot else '')+'.json')
    dest.write_text(json.dumps(result,indent=2)+'\n')
    print(len(reports),'examples,',sum(len(r['sources']) for r in reports.values()),'active tracks,',
          sum(r['changed_source_frame_decisions'] for r in reports.values()),'changed source-frame decisions')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pilot',action='store_true')
    main(parser.parse_args().pilot)
