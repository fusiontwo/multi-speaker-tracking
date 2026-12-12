"""Validate the two released SPATEX evaluation modes against the stored whole-benchmark receipts."""
import csv
import inspect
import json
from pathlib import Path
import sys
import subprocess

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path.insert(0,str(ROOT/'recipes'))
import spatex_official_20261202_collect as c

def main():
    ref=c.read(c.RECORD)
    native=c.tree/'src/training'
    source=(native/'eval.py').read_text()
    assert "enabled=use_amp and device.type == 'cuda'" in source and "getattr(args, 'use_amp', True)" in source
    assert "getattr(args, 'amp_dtype', 'float16')" in source or 'float16' in source
    assert subprocess.check_output(['git','-C',str(c.tree),'rev-parse','HEAD'],text=True).strip()==ref['official_tree']['commit']
    assert c.sha(c.CHECKPOINT)==ref['checkpoint']['sha256']
    audit={}
    for side,python in c.INSTALLATIONS.items():
        E=c.O/('eval-'+side)
        data=ref['installations'][side]
        subsets={}
        for name in c.SUBSETS:
            scenes,sha=c.per_scene(E,name)
            assert sha==data['per_scene_sha256'][name] and len(scenes)==500
            cfg=c.tree/'experiments'/c.experiment(name)/'config.json'
            recipe=c.read(cfg)
            amp=recipe.get('use_amp',True)
            dtype=recipe.get('amp_dtype','float16')
            assert amp and dtype=='float16' and recipe['eval_batch_size']==8
            subsets[name]=dict(rows=len(scenes),csv_sha256=sha,config_sha256=c.sha(cfg),cuda_autocast=dtype,batch=8)
        offsets={}
        for subset,offset in c.DOA_RUNS:
            row=c.doa_run(E,subset,offset,python)
            key='%s %+d'%(subset,offset)
            assert row['per_sample_sha256']==data['doa'][key]['per_sample_sha256']
            offsets[key]=dict(sha256=row['per_sample_sha256'],rows=500,valid=row['valid_scenes'],autocast=False)
        audit[side]=dict(signal=subsets,DOA=offsets,python=str(python))
    cells=list(csv.DictReader(c.TABLE.open()))
    assert len(cells)==31
    assert all(float(r['A'])==float(r['B']) for r in cells)
    strict=[r for r in cells if r['registered_tolerance']]
    assert all(r['inside_registered_tolerance']=='True' for r in strict)
    receipt=dict(tree=ref['official_tree']['commit'],checkpoint=ref['checkpoint'],dataset=ref['dataset'],
        public_source='https://github.com/Wenanzhi/SPATEX',launcher_sha256=c.sha(native/'run_testsets.py'),
        signal_evaluator_sha256=c.sha(native/'eval.py'),direction_evaluator_sha256=c.sha(native/'eval_doa_preservation.py'),
        paths=audit,signed_offsets=6,scenes_per_side=3500,metrics=len(cells),all_registered=len(strict),
        actual_author_machine_command_published=False,publication_comparison='native signal evaluator CUDA FP16 B8; separate direction-preservation invocation disables autocast',
        metric_table_sha256=c.sha(c.TABLE),frozen_verdict_changed=False)
    temp=HERE/'release-protocol.pending'
    temp.write_text(json.dumps(receipt,indent=1)+'\n')
    temp.replace(HERE/'release-protocol.json')
    print('A/B',2*3500,len(cells),len(strict))
if __name__=='__main__':main()
