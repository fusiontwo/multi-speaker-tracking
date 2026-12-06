"""Score one immutable endpoint of the matched single-target exposure experiment."""
import argparse
import hashlib
import importlib.util
import os
from pathlib import Path
import sys
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import run as study


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('arm',choices=('original','radial'))
    parser.add_argument('step',type=int,choices=(757,758))
    args=parser.parse_args()
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    c=study.c
    base=study.training_route.prepare()
    data_path=base/study.training_route.DATA
    spec=importlib.util.spec_from_file_location('bounded_radial_dataset',data_path)
    radial=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(radial)
    cfg=c.read(c.CFG)
    assert c.sha(study.PARENT)==study.PARENT_SHA
    files=[HERE.parent/'registration.md',Path(study.__file__),c.CFG,data_path,
           Path(study.check.dataset.__file__),Path(study.check.network_TACDeFTAN2.__file__)]
    binding=hashlib.sha256(repr([study.PARENT_SHA,c.RELEASE,*map(c.sha,files)]).encode()).hexdigest()
    pop=c.read(study.OUT/'population.json')
    assert pop['binding']==binding
    arm=args.arm
    if args.step==758:
        checkpoint=study.OUT/arm/'resume.pt'
        expected=None
    else:
        info=c.read(HERE.parent/'retained'/(arm+'.json'))
        checkpoint=Path(info['checkpoint']);expected=info['sha256']
    digest=c.sha(checkpoint)
    assert expected is None or expected==digest
    state=torch.load(checkpoint,map_location='cpu',weights_only=False,mmap=True)
    n=args.step-750
    assert state['binding']==binding and state['arm']==arm and state['cursor']==n*8
    assert [u['global_step'] for u in state['updates']]==list(range(751,args.step+1))
    assert {int(v['step']) for v in state['optimizer']['state'].values()}=={args.step}
    assert len(pop['rows'][:state['cursor']])==8*n and any(not all(r['same_images']) for r in pop['rows'][:8*n])
    study.overlay.apply_block_checkpointing()
    model=study.check.network_TACDeFTAN2.Net(**cfg['model_params'])
    model.load_state_dict(state['model'],strict=True)
    del state
    model.requires_grad_(False);model.eval()
    scores={};recap={};rosters={}
    for split,module,key,seed in [('historical',study.check.dataset,'train_data',230),('fresh',radial,'val_data',study.FRESH_SEED)]:
        prefix=study.OUT/'frozen-validation'/str(args.step)/arm/split
        prefix.mkdir(parents=True,exist_ok=True)
        ds=study.dataset(module,cfg,key,seed,0)
        scenes=[c.render(ds,i) for i in range(16)]
        group=c.read(study.OUT/(split+'-inputs.json'))
        assert group==dict(offset=1,rows=[dict(i=i,**c.record(scene)) for i,scene in enumerate(scenes)])
        rosters[split]=c.sha(study.OUT/(split+'-inputs.json'))
        if args.step==758:
            for src in (study.OUT/arm/split).glob('dev-*.json'):
                row=c.read(src)
                assert row['fingerprint']==binding+digest and row['row']['mix']==group['rows'][row['row']['scene']]['mix']
                dst=prefix/src.name
                if dst.exists():
                    assert c.sha(dst)==c.sha(src)
                else:
                    os.link(src,dst)
        scores[split]=study.evaluate(model,scenes,group,prefix,binding+digest)
        del scenes
        counts=dict(normal=0,switched=0,joint=0,quiet=0)
        verified={}
        for i,meta in enumerate(group['rows']):
            path=prefix/f'dev-{i}.json'
            entry=c.read(path)
            assert entry['fingerprint']==binding+digest
            row=entry['row'];assert row['dataset_index']==i and row['mix']==meta['mix']
            hits=[]
            for requested in (0,1):
                cue=row['cues'][str(requested)]
                assert cue['cue']==meta['cue_hashes'][requested]
                snr=cue['si_snr']
                hits.append(snr[requested]>snr[1-requested])
            counts['normal']+=hits[0];counts['switched']+=hits[1]
            counts['joint']+=all(hits);counts['quiet']+=hits[int(meta['power'][1]<meta['power'][0])]
            verified[path.name]=c.sha(path)
        claim=scores[split]['requested']
        assert all(claim[k]==v for k,v in counts.items()) and scores[split]['zero']['joint']==0
        recap[split]=dict(counts=counts,receipts=verified)
    out=dict(arm=arm,global_step=args.step,presentations=8*n,checkpoint_sha256=digest,parent_sha256=study.PARENT_SHA,
             rosters=rosters,scores=scores,independent=recap,training_binding=binding,
             preregistration=c.sha(HERE/'registration.md'),code=c.sha(Path(__file__)))
    c.dump(HERE/(arm+'.json'),out)
    assert not torch.cuda.is_initialized()


if __name__=='__main__':
    main()
