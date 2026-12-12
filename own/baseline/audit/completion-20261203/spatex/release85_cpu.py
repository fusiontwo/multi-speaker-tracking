"""Score the preregistered release control early with the exact matched CPU evaluator and cache."""
import hashlib
import os
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import paired_cpu as implementation
from paired_cpu import c, torch

def main():
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(230)
    import overlay
    ds,net=c.modules()
    overlay.apply_block_checkpointing()
    manifest=c.read(implementation.COR/'preflight.json')
    group=manifest['groups']['heldout']
    data=c.dataset(ds,'heldout')
    scenes=[]
    for row in group['rows']:
        x=c.render(data,row['i'])
        assert dict(i=row['i'],**c.record(x))==row
        scenes.append(x)
    cfg=c.read(c.CFG)
    model=net.Net(**cfg['model_params'])
    model.load_state_dict(c.get_pt(c.TREE/'checkpoints/spatex_variable.pt',c.RELEASE)['model_state_dict'],strict=True)
    paths=[Path(implementation.__file__),HERE/'registration.md',implementation.COR/'preflight.json',c.CFG,
           c.LOCAL/c.MODEL,c.LOCAL/c.DATA]
    common=[c.sha(p) for p in paths]
    folder=HERE/'release85'
    folder.mkdir(exist_ok=True)
    fingerprint=hashlib.sha256(repr(['release85',common,c.HOLD,c.RELEASE]).encode()).hexdigest()+c.RELEASE
    results=implementation.evaluate(model,scenes,group,folder,fingerprint)
    c.dump(HERE/'release85-holdout.json',dict(release=c.RELEASE,scores=results,samples=16,cache_fingerprint=fingerprint))
    assert not torch.cuda.is_initialized()

if __name__=='__main__':
    main()
