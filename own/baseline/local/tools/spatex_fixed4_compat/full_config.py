"""Prepare the pinned fixed-4 single-device training configuration under its writer lock."""
import fcntl
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gate4_resume import write_json


def prepare(release, directory, libri):
    config = json.loads(release.read_bytes())
    for split in ('train_data', 'val_data', 'test_data'):
        config[split]['input_dir'] = str(libri)
    config.update(n_workers=3, gradient_accumulation_steps=8)
    legacy = config.copy()
    config['single_device_ddp_ranks'] = 8
    directory.mkdir(parents=True, exist_ok=True)
    path = directory/'config.json'
    fd = os.open(directory, os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        previous = json.loads(path.read_bytes()) if path.exists() and path.stat().st_size else None
        if previous == config:
            return
        if previous is not None and previous != legacy:
            raise ValueError(f'Existing configuration differs from the fixed-4 release settings: {path}')
        if any(directory.glob('*.pt')) or (directory/'.mid-epoch.tmp').exists():
            raise ValueError(f'Existing training state has no matching eight-rank configuration: {directory}')
        write_json(path, config)
    finally:
        os.close(fd)


if __name__ == '__main__':
    prepare(*(Path(arg) for arg in sys.argv[1:]))
