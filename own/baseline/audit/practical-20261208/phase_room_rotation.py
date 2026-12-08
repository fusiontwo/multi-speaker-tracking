"""Change only the coordinate frame on measured synthetic room responses at fixed waveforms."""
import hashlib
import json
from pathlib import Path
import sys

from flax import nnx
import numpy as np

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / 'resolution-20261207'))
from phase_graft import forward, p


def main():
    r = p.R
    scope, template = p.native.setup()
    small = forward(scope['gd'], scope['rest'], scope['hp'], scope['ut'])
    cu, mh, _, ut = r.import_official()
    hp = mh.HParams()
    gd, weights, rest = nnx.split(cu.load_model(checkpoint_path=r.tb.CKPT, hparams=hp), nnx.Param, ...)
    models = [('public_6m', forward(gd, rest, hp, ut), weights)]
    for name, ck in [('small_98656', p.PARENT), ('small_122656', p.PREV/'phase-transfer/arbitrary_array-endpoint.npz')]:
        models.append((name, small, r.tree_load(ck, template)[0]))
    pool = r.load_pool(r.val_pool_files(96), threads=1)
    win = r.Window()
    win.shards = {0:r.load_shard(r.VALBANK)}
    win.keys, win.counts = [0], [len(win.shards[0]['length'])]
    result = dict(rir_bank_sha256=p.native.sha(r.VALBANK), arrays={})
    for channels in (4,7):
        b = r.assemble(np.random.default_rng(12491+channels), channels, 64, win, pool, label_empty_context=True)
        wave = r.make_fns(scope['gd'],scope['rest'],scope['hp'],scope['ut'])['wave'](r.to_device(b))
        wave = np.asarray(wave)
        valid = b['keep_s'].astype(bool)
        wave, mics, truth = wave[valid], b['mics'][valid], b['truth'][valid,0]
        rotation = np.array([[0.,1,0],[-1,0,0],[0,0,1]])
        native = b['mpe'][valid]
        turned = r.mpe_batch(mics @ rotation).astype('f4')
        out = dict(speech_frames=len(truth), physical_wave_sha256=hashlib.sha256(wave.tobytes()).hexdigest(), models={})
        for name, predict, params in models:
            estimates = []
            scores = {}
            for label, geo, angles in [('native',native,truth),('rotated_frame',turned,truth+90)]:
                logits = np.concatenate([np.asarray(predict(params,wave[i:i+4],geo[i:i+4])[0])
                                         for i in range(0,len(truth),4)])
                forced, full = logits[:,:r.NO_AZ].argmax(1), logits.argmax(1)
                estimates.append(r.grids()[0][forced])
                scores[label] = p.G._gate3d_azimuth_metrics(np.stack([forced,full],1), angles, r.grids()[0])
            response = (estimates[1]-estimates[0]+180)%360-180
            scores.update(turned_90_within_10=int((np.abs(response-90)<=10).sum()),
                          unchanged=int((response==0).sum()))
            out['models'][name] = scores
        result['arrays'][channels] = out
    path = here/'phase-room-rotation.json'
    tmp = path.with_suffix('.pending')
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    tmp.replace(path)


if __name__ == '__main__':
    main()
