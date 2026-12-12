"""Pack reachable historical versions of the baseline evidence and verify each blob in isolation."""
import argparse
import fcntl
import filecmp
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

base = Path(__file__).resolve().parents[2]
assets = (base/'.artifacts').resolve()
paths = ('evidence/execution-members.json','evidence/output-files.json',
         'evidence/execution-updates.tar.gz','evidence/execution.tar.gz')


def git(*args, **kwargs):
    return subprocess.check_output(['git', *args], cwd=base, **kwargs)


def fingerprint(oid, env=None):
    with subprocess.Popen(['git','cat-file','blob',oid], cwd=base, env=env, stdout=subprocess.PIPE) as proc:
        digest = hashlib.file_digest(proc.stdout,'sha256').hexdigest()
        assert proc.wait() == 0
    return digest


def sync(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def consolidate(rows, objects, receipts):
    temp_parent = assets/'staging'
    loose_bytes = sum(p.stat().st_size for _,p,_ in rows)
    assert objects.stat().st_dev == temp_parent.stat().st_dev
    if shutil.disk_usage(temp_parent).free <= 2*loose_bytes:
        raise RuntimeError('Not enough free space to construct and verify this temporary pack.')
    with tempfile.TemporaryDirectory(dir=temp_parent, prefix='baseline-git-pack-') as temp:
        isolated = Path(temp)/'objects'
        packs = isolated/'pack'
        packs.mkdir(parents=True)
        oids = [oid for oid,_,_ in rows]
        checked = {oid:fingerprint(oid) for oid in oids}
        pack_id = git('pack-objects','--threads=1','--window=6','--depth=20','--window-memory=128m',
                      str(packs/'pack'),input=''.join(x+'\n' for x in oids).encode()).decode().strip()
        index = packs/f'pack-{pack_id}.idx'
        verified = git('verify-pack','-v',str(index)).decode().splitlines()
        assert {line.split()[0] for line in verified if len(line.split())>=5 and line.split()[1]=='blob'} == set(oids)
        env = os.environ.copy()
        env.update(GIT_OBJECT_DIRECTORY=str(isolated),GIT_ALTERNATE_OBJECT_DIRECTORIES='')
        assert all(fingerprint(oid,env)==checked[oid] for oid in oids)
        files = sorted(packs.glob('pack-'+pack_id+'.*'),key=lambda p:p.suffix=='.idx')
        assert {p.suffix for p in files} >= {'.idx','.pack'}
        packed_bytes = sum(p.stat().st_size for p in files)
        if packed_bytes >= loose_bytes:
            print('No saving', len(rows), packed_bytes, loose_bytes,flush=True)
            return
        # Publish the index last. Only specific reachable, double-verified blobs from the four paths can be retired.
        for part in files:
            sync(part)
            dest = objects/'pack'/part.name
            if dest.exists():
                assert filecmp.cmp(part,dest,shallow=False)
            else:
                os.link(part,dest)
        sync(objects/'pack')
        rows_receipt = []
        for oid,p,original_path in rows:
            assert p==objects/oid[:2]/oid[2:] and not p.is_symlink() and p.stat().st_nlink==1
            rows_receipt.append(dict(oid=oid,sha256=checked[oid],file=original_path,loose_bytes=p.stat().st_size))
        receipt = dict(pack=pack_id,loose_bytes=loose_bytes,packed_bytes=packed_bytes,blobs=rows_receipt)
        receipts.mkdir(exist_ok=True,parents=True)
        log = receipts/(pack_id+'.json')
        log.write_text(json.dumps(receipt,indent=2)+'\n')
        sync(log)
        sync(receipts)
        for _,p,_ in rows:
            p.unlink()
        for directory in {p.parent for _,p,_ in rows}:
            sync(directory)
        assert all(fingerprint(oid)==checked[oid] for oid in oids)
        print(pack_id,len(rows),loose_bytes,packed_bytes,loose_bytes-packed_bytes,flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('group',choices=['manifests','archives'])
    args=parser.parse_args()
    selected = paths[:2] if args.group=='manifests' else paths[2:]
    objects = Path(git('rev-parse','--path-format=absolute','--git-path','objects').decode().strip())
    prefix = git('rev-parse','--show-prefix').decode().strip()
    assert (objects/'pack').is_dir() and not objects.is_symlink()
    listed = git('rev-list','--objects','HEAD','--',*selected).decode().splitlines()
    receipts = assets/'outputs/baseline-evidence-git-storage'
    with (assets/'evidence-git-storage.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        for name in selected:
            group=[]
            size=0
            for line in listed:
                oid,_,path=line.partition(' ')
                if path!=prefix+name:
                    continue
                p=objects/oid[:2]/oid[2:]
                if not p.is_file():
                    continue
                n=p.stat().st_size
                if group and size+n>150<<20:
                    consolidate(group,objects,receipts)
                    group=[]
                    size=0
                group.append((oid,p,path))
                size+=n
            if group:
                consolidate(group,objects,receipts)


if __name__=='__main__':
    main()
