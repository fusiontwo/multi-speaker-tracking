"""Relocate the closed NeMo comparison outputs while preserving paths, scores and raw bytes."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from move_nemo_captures import MOUNT, move_capture, private_directory
from move_snapshot import sync_dir

OUT = HERE.parents[1]/'.artifacts/outputs'

def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        while block := stream.read(4 << 20):
            h.update(block)
            os.posix_fadvise(stream.fileno(), stream.tell()-len(block), len(block), os.POSIX_FADV_DONTNEED)
    return h.hexdigest()


def write(path, value):
    tmp = path.with_suffix('.pending')
    with tmp.open('w') as f:
        json.dump(value,f,indent=2)
        f.write('\n')
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)
    sync_dir(path.parent)


def inventory(manifest, native):
    if manifest.exists():
        return
    if native:
        paths = sorted(OUT.glob('nemo-official-cu*/predictions.pt'))
        assert len(paths) == 39
    else:
        paths = sorted(OUT.glob('nemotron-paperfaithful-20261202/card-*/predictions.pt'))
        paths += sorted(OUT.glob('nemo-card-card-default-*/predictions.pt'))
        paths += sorted((OUT/'nemo-first-divergence-nemo-official-cu13-sdm-30.4-EN2002b').glob('cu*/calls.pt'))
        assert len(paths) == 54
    rows = []
    for p in paths:
        info = p.lstat()
        assert p.is_file() and not p.is_symlink() and info.st_nlink == 1
        evidence = p.parent/('log.txt' if p.name=='calls.pt' else 'score.json')
        assert evidence.is_file()
        if evidence.suffix == '.json':
            assert json.loads(evidence.read_bytes())['recordings'] > 0
        rows.append(dict(file=str(p.relative_to(OUT)), bytes=info.st_size,
                         allocated_bytes=info.st_blocks*512, sha256=digest(p),
                         evidence=str(evidence.relative_to(OUT)), evidence_sha256=digest(evidence)))
    write(manifest,rows)


def move(manifest, destination, result):
    import torch
    volume = subprocess.check_output(['findmnt','-nro','UUID,FSTYPE','-M',str(MOUNT)],text=True).split()
    if volume != ['1897C4D00B061E53','ntfs3'] or os.statvfs(MOUNT).f_flag & os.ST_RDONLY:
        raise RuntimeError('Expected writable archive volume')
    private_directory(destination)
    rows = json.loads(manifest.read_bytes())
    before = shutil.disk_usage(OUT).free
    checked = []
    for item in rows:
        name = Path(item['file'])
        if name.is_absolute() or '..' in name.parts:
            raise ValueError(name)
        source, target = OUT/name, destination/name
        for i in range(1,len(name.parts)):
            private_directory(destination/Path(*name.parts[:i]))
        assert digest(OUT/item['evidence']) == item['evidence_sha256']
        assert source.stat().st_size == item['bytes']
        move_capture(source, target, item['sha256'])
        value = torch.load(source,map_location='cpu',mmap=True,weights_only=True)
        tensors = [v for v in torch.utils._pytree.tree_leaves(value) if isinstance(v,torch.Tensor)]
        assert tensors and all(v.device.type=='cpu' for v in tensors)
        if source.name=='predictions.pt':
            ids = value['metadata']['recording_ids']
            score = json.loads((OUT/item['evidence']).read_bytes())
            assert len(value['predictions']) == len(ids) and len(set(ids)) == score['recordings']
        checked.append(dict(file=str(name),tensors=len(tensors),elements=sum(v.numel() for v in tensors)))
        del value, tensors
    if result.exists():
        assert json.loads(result.read_bytes())['old_path_reads'] == checked
    else:
        write(result,dict(source=str(OUT),destination=str(destination),inventory_sha256=digest(manifest),
                          source_free_before=before,source_free_after=shutil.disk_usage(OUT).free,
                          destination_free=shutil.disk_usage(destination).free,old_path_reads=checked))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('inventory','move'))
    parser.add_argument('--native', action='store_true', help='Use the closed CUDA 12/13 native evaluation outputs')
    args = parser.parse_args()
    group = 'native' if args.native else 'comparisons'
    manifest = HERE/('nemo-native-inventory.json' if args.native else 'nemo-comparison-inventory.json')
    with (OUT/'.nemo-comparison-archive.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if args.action == 'inventory':
            inventory(manifest,args.native)
        else:
            move(manifest,MOUNT/f'baseline-nemo-{group}-20261209',HERE/f'nemo-{group}-move.json')
