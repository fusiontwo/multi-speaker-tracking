"""Continue one native B meeting from its own complete, immutable segmentation batches."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent
NATIVE=HERE.parents[1]/'diarizen-v2-followup'
sys.path.insert(0,str(NATIVE))
import full_meeting as suite
UID='L_R004S06C01'
SIDE='comparison'


def run(stage):
    import inspect
    import numpy as np
    import torch
    from diarizen.pipelines.inference import DiariZenPipeline
    import full_infer
    reg=suite.load(suite.REG)
    row,=[r for r in reg['rows'] if r['uri']==UID]
    saved,=tuple((suite.OUT/UID/SIDE).glob('attempt-*'))
    state=suite.load(saved/'runtime.json')
    assert state['uri']==UID and state['side']==SIDE and state['reg_sha256']==suite.sha(suite.REG)
    assert state['decoded_float32_sha256']==row['pcm_float32_sha256'] and state['flac_sha256']==suite.sha(row['path'])
    assert suite.load(saved/'progress.json')['stage']=='embeddings'
    for name,digest in reg['file_sha256'].items():
        assert suite.sha(name)==digest,name
    for name,digest in reg['checkpoint_sha256'].items():
        assert suite.sha(suite.ART/'models'/name)==digest,name
    batches=sorted(saved.glob('powerset-*.npy'))
    assert batches and [b.name for b in batches]==[f'powerset-{i:04d}.npy' for i in range(len(batches))]
    shapes=[np.load(p,mmap_mode='r').shape for p in batches]
    chunks=1+(max(0,row['frames']-256000)+25599)//25600
    # Official slide() evaluates the padded final window separately, even when
    # the preceding batch of complete windows is itself short.
    full=max(0,1+(row['frames']-256000)//25600)
    expected=[min(reg['batch_size'],full-i) for i in range(0,full,reg['batch_size'])]+[1]*(chunks-full)
    assert [s[0] for s in shapes]==expected and sum(expected)==chunks
    assert suite.sha(batches[0])!=suite.sha(batches[-1])
    bound={p.name:suite.sha(p) for p in [*batches,saved/'hard_activity.npy',saved/'filtered_activity.npy']}
    group=stage/UID
    output=group/SIDE/'attempt-cache-continuation'
    output.mkdir(parents=True,exist_ok=True)
    raw_init=DiariZenPipeline.__init__
    cursor=0
    controls=[]
    def attach(p,*args,**kwargs):
        nonlocal cursor
        raw_init(p,*args,**kwargs)
        module=p._segmentation.model
        native=module.forward
        assert suite.sha(inspect.getfile(type(module)))==reg['canonical_source_sha256']['diarizen/models/eend/model_wavlm_conformer.py']
        def reuse(waveform,*a,**kw):
            nonlocal cursor
            i=cursor
            cursor+=1
            path=batches[i]
            assert suite.sha(path)==bound[path.name]
            archived=torch.from_numpy(np.load(path,allow_pickle=False))
            assert len(waveform)==archived.shape[0] and waveform.device.type=='cpu'
            if i in (0,len(batches)-1):
                fresh=native(waveform,*a,**kw)
                assert torch.equal(archived,fresh)
                assert not torch.equal(archived.flip((1,)),fresh)
                controls.append(i)
            return archived
        module.forward=reuse
    DiariZenPipeline.__init__=attach
    try:
        full_infer.infer(suite.REG,UID,SIDE,output)
    finally:
        DiariZenPipeline.__init__=raw_init
    assert cursor==len(batches) and controls==[0,len(batches)-1]
    b=suite.load(output/'receipt.json')
    for key,wanted in bound.items():
        assert b['arrays'][Path(key).stem]['sha256']==wanted,key
    if not (group/'release').exists():
        (group/'release').symlink_to(suite.OUT/UID/'release',target_is_directory=True)
    suite.save(group/SIDE/'inference.json',dict(attempt=output.name,receipt_sha256=suite.sha(output/'receipt.json')))
    full_infer.compare(group)
    ref=suite.OUT/UID/'reference.rttm'
    assert suite.sha(ref)==row['reference_sha256']
    bscore=suite.score(group/SIDE,UID,ref,[output/'hyp.rttm'])
    a=suite.load(group/'release/score.json')
    pair=suite.load(group/'stages.json')
    suite.save(stage/'result.json',dict(uid=UID,source_attempt=str(saved),native_release=a,continued_comparison=bscore,
        original_registration_sha256=suite.sha(suite.REG),design_sha256=suite.sha(HERE/'resume-design.md'),
        continuation_code_sha256=suite.sha(Path(__file__)),native_worker_sha256=suite.sha(NATIVE/'full_infer.py'),
        batch_files=bound,computed_control_batches=controls,segmentation_chunks=chunks,pcm_sha256=row['pcm_float32_sha256'],
        continued_rttm_sha256=b['rttm_sha256'],continued_receipt_sha256=suite.sha(output/'receipt.json'),
        stage_compare_sha256=suite.sha(group/'stages.json'),rttm_equal=pair['rttm_byte_equal'],
        same_components=a['components_us']==bscore['components_us'],storage='private tmpfs'))


if __name__=='__main__':
    run(Path(sys.argv[1]))
