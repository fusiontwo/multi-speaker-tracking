"""Launch the pinned author prior trainer with current PyTorch iterator and checkpoint I/O."""
from functools import partial
from importlib import util
from pathlib import Path
import runpy
import subprocess
import sys
from tempfile import TemporaryDirectory

VENDOR = Path(__file__).resolve().parents[2] / 'vendor/arraydps'
PATCH = Path(__file__).with_name('learner_compat.patch')


def load_learner(directory):
    sys.path.insert(0, str(VENDOR))
    source = VENDOR / 'src/learner.py'
    output = directory / 'learner.py'
    subprocess.run(['patch', '--batch', '--fuzz=0', '-o', str(output), str(source), str(PATCH)], check=True)
    spec = util.spec_from_file_location('src.learner', output)
    module = util.module_from_spec(spec)
    spec.loader.exec_module(module)
    sys.modules['src.learner'] = module
    return module.Learner


def main():
    with TemporaryDirectory(prefix='arraydps-learner-') as name:
        load_learner(Path(name))
        from src import dataset_libritts
        dataset_libritts.LIBRITTS_TrainSet = partial(
            dataset_libritts.LIBRITTS_TrainSet, urls=['train-clean-100', 'train-clean-360'])
        if not any(arg.startswith('--config-name') or arg == '-cn' for arg in sys.argv[1:]):
            sys.argv.insert(1, '--config-name=conf_libritts_unet1d_attention_8k')
        runpy.run_path(str(VENDOR / 'train.py'), run_name='__main__')


if __name__ == '__main__':
    main()
