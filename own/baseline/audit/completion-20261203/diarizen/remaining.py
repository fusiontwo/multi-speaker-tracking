"""Use the registered whole-meeting driver after verifying a continued segmentation boundary."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
SOURCE=HERE.parents[1]/'diarizen-v2-followup/full-meeting'
REG=SOURCE/'preregistration.json'


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def link(path,to):
    if path.is_symlink():
        assert path.readlink()==to
    else:
        path.symlink_to(to)


def setup(stage,restored):
    view=stage/'view'
    view.mkdir(exist_ok=True)
    original=Path('/tmp/diar-original')
    for name in ('preregistration.json','provenance.json'):
        link(view/name,original/name)
    reg=read(REG)
    proof=read(HERE/'continued.json')
    uid=proof['uid']
    assert proof['original_registration_sha256']==sha(REG)
    for item in reg['run_order']:
        if item==uid:
            break
        assert (SOURCE/item/'stages.json').is_file()
        link(view/item,original/item)
    group=restored/uid
    b=group/'comparison'
    scored=dict(**proof['continued_comparison'],rttm_sha256=proof['continued_rttm_sha256'],
                inference_receipt_sha256=proof['continued_receipt_sha256'])
    if (b/'score.json').exists():
        assert read(b/'score.json')==scored
    else:
        (b/'score.json').write_text(json.dumps(scored,indent=2)+'\n')
    folder=view/uid
    folder.mkdir(exist_ok=True)
    for name in ('release','reference.rttm'):
        link(folder/name,original/uid/name)
    for name in ('stages.json','comparison'):
        link(folder/name,Path('/tmp/diar-continuation')/uid/name)
    for name in ('tmp','cache'):
        (view/name).mkdir(exist_ok=True)


def export(stage):
    reg=read(REG)
    first=reg['run_order'].index(read(HERE/'continued.json')['uid'])+1
    result={}
    for uid in reg['run_order'][first:]:
        group=stage/'view'/uid
        if not (group/'stages.json').is_file():
            continue
        entry=dict(stage_sha256=sha(group/'stages.json'),sides={})
        for side in ('release','comparison'):
            directory=group/side
            committed=read(directory/'inference.json')
            attempt=directory/committed['attempt']
            raw=read(attempt/'receipt.json')
            scored=read(directory/'score.json')
            assert committed['receipt_sha256']==sha(attempt/'receipt.json')==scored['inference_receipt_sha256']
            assert raw['reg_sha256']==sha(REG) and raw['rttm_sha256']==sha(attempt/'hyp.rttm')==scored['rttm_sha256']
            assert sha(directory/'dscore.txt')==scored['dscore_sha256'] and sha(directory/'md-eval.txt')==scored['md_eval_sha256']
            entry['sides'][side]=dict(attempt=committed['attempt'],sha256=committed['receipt_sha256'],score=scored['DER_percent'],
                rttm_sha256=raw['rttm_sha256'],components=scored['components_us'])
        entry['rttm_equal']=entry['sides']['release']['rttm_sha256']==entry['sides']['comparison']['rttm_sha256']
        assert entry['rttm_equal']==read(group/'stages.json')['rttm_byte_equal']
        result[uid]=entry
    report=dict(registered_order=reg['run_order'],reg_sha256=sha(REG),finished_here=result)
    finish=stage/'view/complete.json'
    if finish.is_file():
        complete=read(finish)
        assert complete['reg_sha256']==sha(REG) and complete['recordings']==20 and len(result)==20-first
        report['complete']=complete
    target=HERE/'remaining-progress.json'
    if not target.exists() or read(target)!=report:
        pending=target.with_suffix('.pending')
        pending.write_text(json.dumps(report,indent=1)+'\n')
        pending.replace(target)
    return report


def archive(stage,result):
    # Archive newly completed recording directories using their real names only if
    # the ordinary producer has not created them. Never modify an existing attempt.
    import ctypes
    libc=ctypes.CDLL(None,use_errno=True)
    for uid,receipt in result['finished_here'].items():
        source=stage/'view'/uid
        destination=SOURCE/uid
        if destination.exists():
            continue
        files=[p for p in source.rglob('*') if p.is_file()]
        size=sum(p.stat().st_size for p in files)
        if shutil.disk_usage(SOURCE).free < 43_200_000_000+size:
            return
        with tempfile.TemporaryDirectory(dir=SOURCE,prefix='.copy-from-ram-') as tmp:
            copy=Path(tmp)/uid
            shutil.copytree(source,copy)
            assert all(sha(p)==sha(copy/p.relative_to(source)) for p in files)
            assert sha(copy/'stages.json')==receipt['stage_sha256']
            moved=libc.renameat2(-100,os.fsencode(copy),-100,os.fsencode(destination),1)
            if moved and ctypes.get_errno()!=17:
                raise OSError(ctypes.get_errno(),os.strerror(ctypes.get_errno()))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('operation',choices=['setup','monitor'])
    p.add_argument('stage',type=Path)
    args=p.parse_args()
    assert args.stage.parent==Path('/dev/shm') and args.stage.stat().st_uid==os.getuid()
    if args.operation=='setup':
        setup(args.stage,Path((HERE/'continue.path').read_text().strip()))
    else:
        while True:
            result=export(args.stage)
            if shutil.disk_usage(SOURCE).free>=43_200_000_000:
                archive(args.stage,result)
                original_active=subprocess.run(['systemctl','--user','--quiet','is-active','diarizen-v2-aishell4-full-cpu']).returncode==0
                freezer=subprocess.check_output(['systemctl','--user','show','diarizen-v2-aishell4-full-cpu','-p','FreezerState','--value'],text=True).strip()
                if original_active and freezer=='running':
                    # The production process owns the same unprocessed meetings after recovery.
                    # Only the supplemental producer yields. Retain all private RAM intermediates.
                    subprocess.run(['systemctl','--user','stop','diarizen-aishell4-remaining-ram-1203'],check=False)
                    break
                if 'complete' in result and all((SOURCE/k).exists() for k in result['finished_here']):
                    break
            time.sleep(30)
