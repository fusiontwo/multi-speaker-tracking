"""Modified inference control for a square-trained 1.5M on held-out room responses.

Use the first microphone's radial bearing as the x axis, then present channels in
counterclockwise order as in a yawed training square. Undo the rigid frame change
on predicted directions. Neither operation uses a source angle or target audio.
"""
from pathlib import Path
import sys

import numpy as np

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here))
from phase_room_rotation import p, forward


def reframe(wave, mics):
    mics = mics - mics.mean(axis=1, keepdims=True)
    radii = np.linalg.norm(mics[:,:,:2], axis=2)
    # A mic on the vertical axis has no horizontal bearing. Use its farthest partner.
    idx = np.where(radii[:,0] > 1e-9, 0, radii.argmax(1))
    ray = mics[np.arange(len(mics)),idx]
    angle = np.arctan2(ray[:,1], ray[:,0])
    c, s = np.cos(angle)[:,None], np.sin(angle)[:,None]
    x, y, z = mics.transpose(2,0,1)
    local = np.stack([x*c+y*s, y*c-x*s, z], axis=2)
    bearing = np.arctan2(local[:,:,1], local[:,:,0]) % (2*np.pi)
    bearing[np.arange(len(mics)),idx] = 0
    order = np.argsort(bearing, axis=1, kind='stable')
    return np.take_along_axis(wave,order[:,None,:],2), np.take_along_axis(local,order[:,:,None],1), np.degrees(angle)


def main():
    r = p.R
    scope, template = p.native.setup()
    predict = forward(scope['gd'],scope['rest'],scope['hp'],scope['ut'])
    params = r.tree_load(p.PARENT,template)[0]
    render = r.make_fns(scope['gd'],scope['rest'],scope['hp'],scope['ut'])['wave']
    win = r.Window()
    win.shards = {0:r.load_shard(r.VALBANK)}
    win.keys, win.counts = [0], [len(win.shards[0]['length'])]
    pool = r.load_pool(r.val_pool_files(96),threads=1)
    result = {}
    for channels in (4,7):
        b = r.assemble(np.random.default_rng(87343+channels), channels, 128, win, pool, label_empty_context=True)
        wave = np.asarray(render(r.to_device(b)))
        valid = b['keep_s'].astype(bool)
        wave, mics, angles = wave[valid], b['mics'][valid], b['truth'][valid,0]
        rotated, xyz, offset = reframe(wave, mics)
        panels = {}
        for name, w, z, yaw in [('native',wave,mics,0), ('array_frame',rotated,xyz,offset)]:
            emb = r.mpe_batch(z).astype('f4')
            logits = np.concatenate([np.asarray(predict(params,w[i:i+4],emb[i:i+4])[0]) for i in range(0,len(w),4)])
            labels = np.stack([logits[:,:r.NO_AZ].argmax(1),logits.argmax(1)],1)
            panels[name] = p.G._gate3d_azimuth_metrics(labels, angles-yaw, r.grids()[0])
        result[channels] = panels
    r.write_json(here/'phase-array-frame.json',result)


if __name__ == '__main__':
    main()
