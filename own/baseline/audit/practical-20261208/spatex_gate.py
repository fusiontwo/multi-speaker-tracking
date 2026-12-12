"""Remove front/back information from each learned cue gate on the fixed linear array."""
from pathlib import Path
from unittest.mock import patch
import sys

import numpy as np
import torch

here = Path(__file__).resolve().parent
previous = here.parent / 'resolution-20261207'
sys.path.insert(0, str(previous))
from spatex_crossed_scenes import ds, f, s


@torch.inference_mode()
def run():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    cfg = s.read(s.CFG)
    model = f.net.Net(**cfg['model_params']).cpu().eval()
    fixed = f.OUT.parent / 'matched-supervision/single/levels/checkpoint.pt'
    weights = torch.load(fixed, map_location='cpu', weights_only=False)
    assert weights['global_step'] == 3400
    model.load_state_dict(weights['model'])
    assert model.cue_mode == 'doa_only' and model.geometry_embedding_type == 'static'
    meta = s.read(s.HERE/'preflight.json')
    result = dict(fixed_sha256=s.sha(fixed), manifest_sha256=s.sha(s.HERE/'preflight.json'), splits={})
    for split, key, part, seed in [('train','gate','train',230), ('dev','validation','val',42)]:
        data = ds.LibriSpeechTSEDataset(**cfg[part+'_data'], random_seed=seed)
        scenes = f.scene_table(key, meta)
        old = s.read(previous/'spatex-crossed-scenes'/f'{split}_room-{split}_speech.json')
        rows = []
        for i, scene in enumerate(scenes):
            angles = old['origins'][i]['actual_azimuths']
            for gain in (-9,9):
                batch, images = f.batch(scene, 0, gain, False, False)
                mix, _, en, _, mask, xyz, _ = ds.unpack_batch(batch, 'cpu')
                assert not xyz[0, mask[0].bool(), 1:].any()
                choices = []
                for target, angle in enumerate(angles):
                    cue = scene['cues'][target][None]
                    mirror = data._get_azim_vector((180-angle)%360)[None]
                    assert torch.equal(cue, data._get_azim_vector(angle)[None])
                    def symmetric_gate(layer, direction, activity, x):
                        gate = model.azim_embedding[layer]
                        value = (gate(direction) + gate(mirror)) / 2
                        return x * value[:,None,:,None,None]
                    with patch.object(model, '_gate', symmetric_gate):
                        wave = model(mix, None, en, cue, mic_mask=mask, mic_xyz=xyz)[0,0].double().numpy()
                    scores = [f.si_snr(wave, ref.double().numpy()) for ref in images[:,0]]
                    assert np.isfinite(scores).all()
                    choices.append(int(np.argmax(scores)))
                quiet = int(gain < 0)
                rows.append(dict(scene=i, gain=gain, choices=choices, joint=choices==[0,1],
                                 quiet=choices[quiet]==quiet))
        result['splits'][split] = dict(rows=rows, joint=sum(r['joint'] for r in rows),
                                       quiet=sum(r['quiet'] for r in rows),
                                       fixed=old['results']['single_adam_3400']['quiet'],
                                       release=old['results']['variable_epoch_85']['quiet'])
        s.dump(here/'spatex-gate.json', result)


if __name__ == '__main__':
    run()
