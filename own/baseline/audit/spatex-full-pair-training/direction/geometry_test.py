"""Apply the proposed diff to an isolated copy and exercise the dataset entry point."""
import importlib.util
import math
import subprocess
from tempfile import TemporaryDirectory
from unittest.mock import patch
import numpy as np
from common import *
from levels import placement, delta_angle, dataset, pra

def scenario(module):
    directions=[28.,200.,90.,270.,315.]
    room_dim=[5.,4.,3.]
    points=[]
    add=pra.ShoeBox.add_source
    def observe(room,p,*args,**kwargs):
        points.append(p)
        return add(room,p,*args,**kwargs)
    with patch.object(pra.ShoeBox,'add_source',observe):
        full,direct=module._generate_room_rirs(directions,n_mics=4,room_dim=room_dim,source_distance=3.,
                                               rt60=.18,return_direct=True)
    assert len(points)==10 and points[:5]==points[5:] and all(r.shape[0]==4 for r in full+direct)
    assert np.isfinite(np.concatenate([r.flatten() for r in full+direct])).all()
    for x,y,z in points:
        assert .05-1e-12<=x<=4.95+1e-12 and .05-1e-12<=y<=3.95+1e-12
    return [delta_angle(a,math.degrees(math.atan2(x-2.5,y-2.))) for a,(x,y,z) in zip(directions,points)]

def main():
    path=TREE/'src/training/dataset.py'
    digest=sha(path)
    assert digest=='624e744ded3792475a0094eb41d9ba554ddfcc2a554e237feb6a586f218c1d01'
    with TemporaryDirectory(dir=OUT) as tmp:
        target=Path(tmp)/'dataset.py'
        subprocess.run(['patch','--quiet','-o',str(target),str(path),str(OUT/'preserve-rendered-azimuth.patch')],check=True)
        spec=importlib.util.spec_from_file_location('radial_dataset',target)
        fixed=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(fixed)
        bad=scenario(dataset)
        good=scenario(fixed)
        assert max(bad)>1 and max(good)<1e-10
        measured=read(OUT/'levels.json')['rows']
        checked=[]
        for split,k,seed in [('gate','train_data',230),('validation','val_data',42)]:
            ds=fixed.LibriSpeechTSEDataset(**cfg[k],random_seed=seed,return_source_components=True)
            split_rows=[r for r in measured if r['split']==split]
            hit=[r for r in split_rows if max(r['placement']['error_deg'])>1e-8]
            control=next(r for r in split_rows if max(r['placement']['error_deg'])<1e-8)
            for row in [*hit,control]:
                i=row['i']
                item,after=placement(fixed,ds,i)
                before=row['placement']
                frozen=scene(split,i)
                identical=[]
                for j,err in enumerate(before['error_deg']):
                    assert after['error_deg'][j]<1e-10
                    same=torch.equal(item['source_components'][j],frozen['images'][j])
                    identical.append(same)
                    if err<1e-8:
                        assert after['positions'][j]==before['positions'][j] and same
                    else:
                        assert not same
                assert tensor_hash(item['azim_vec'])==tensor_hash(frozen['cues'][0])
                assert torch.equal(item['enrollment'],frozen['batch']['enrollment'][0])
                assert torch.equal(item['target'],item['source_components'][0])
                a,b,c=item['source_components']
                assert torch.equal((a+b)+c,item['mixture'])
                assert torch.equal(item['mixture'],frozen['batch']['mixture'][0])==all(identical)
                checked.append(dict(split=split,i=i,image_bitwise_equal=identical,before=before['error_deg'],after=after['error_deg']))
    assert sha(path)==digest
    finish('geometry-regression.json',dict(source_sha=digest,patch_sha=sha(OUT/'preserve-rendered-azimuth.patch'),
           synthetic_old_error_deg=bad,synthetic_new_error_deg=good,actual_scenes=checked))
if __name__=='__main__':
    main()
