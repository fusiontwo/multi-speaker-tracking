"""Relocate a closed November recovery bundle and validate its original Git restore path."""
import argparse
import fcntl
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from move_closed_nemo import write
from move_nemo_captures import MOUNT, move_closed_file, private_directory

BUNDLES = {
    'snapshot': ('baseline-snapshot-20261125-Wd5Cwo', 'history.sha256', 'refs', 'HEAD',
                 'c843e8f04a2f96576210a538fa455123895ea96c2a53322b8c2fcbac62991f0b'),
    'backup': ('baseline-backup-20261125-zHoBz4', 'history.bundle.sha256', 'original-refs', 'original-head',
               'bb99e3549bd6bd0f7eb93112a748a7715385e6dd1a8c5d6e5a70a4cea96a27a5'),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', choices=BUNDLES)
    key = parser.parse_args().archive
    name, manifest, refs, head, checksum = BUNDLES[key]
    source_dir = Path.home()/name
    source = source_dir/'history.bundle'
    assert (source_dir/manifest).read_text().split() == [checksum, str(source)]
    expected = set((source_dir/refs).read_text().splitlines())
    original_head = (source_dir/head).read_text().strip()
    expected.add(original_head + ' HEAD')
    assert len(expected) == 19
    mount = subprocess.check_output(['findmnt','-nro','UUID,FSTYPE','-M',str(MOUNT)],text=True).split()
    if mount != ['1897C4D00B061E53','ntfs3'] or os.statvfs(MOUNT).f_flag & os.ST_RDONLY:
        raise RuntimeError('Expected the writable archive volume')
    directory = MOUNT/name
    private_directory(directory)
    target = directory/source.name
    with (directory/'.transfer.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        before = shutil.disk_usage(source_dir).free
        size = move_closed_file(source, target, checksum)
        listed = subprocess.check_output(['git', 'bundle', 'list-heads', str(source)],text=True)
        assert set(listed.splitlines()) == expected
        subprocess.run(['git', 'bundle', 'verify', str(source)], check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        result = HERE/f'history-{key}-move.json'
        if not result.exists():
            write(result,dict(original_path=str(source), destination=str(target), sha256=checksum,
                  bytes=size, original_head=original_head, git_bundle_verify=True, refs=len(expected),
                  refs_manifest_sha256=hashlib.sha256((source_dir/refs).read_bytes()).hexdigest(),
                  source_free_before=before, source_free_after=shutil.disk_usage(source_dir).free,
                  destination_free=shutil.disk_usage(directory).free))


if __name__ == '__main__':
    main()
