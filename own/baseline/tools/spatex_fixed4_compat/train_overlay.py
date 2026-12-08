"""Run the official SPATEX trainer with the fixed-4 compatibility overlays.

Usage (cwd = official tree root): python -I train_overlay.py <exp_dir> [official train.py arguments]
Environment:
  SPATEX_CKPT_BLOCKS=1          apply overlay.apply_block_checkpointing() (default 1)
  SPATEX_MEM_FRACTION=0.711     torch.cuda.set_per_process_memory_fraction (L lease cap 11.0 GiB of 15.47 GiB)
  SPATEX_SEGMENT_EPOCHS=N       leave cleanly (exit code 0) after N epochs of this process have been checkpointed
                                (the exit happens after the official save_checkpoint + save_graph of that epoch)
  SPATEX_CHECKPOINT_EVERY_STEPS=N  opt in to mid-epoch recovery every N accumulation groups (0/off by default).
                                  Rerun the same epoch to resume <exp_dir>/mid-epoch.pt.

For the fixed-4 full recipe, export SPATEX_CHECKPOINT_EVERY_STEPS=100 in its launch environment.
The recipe passes this through and selects the first epoch missing its numbered checkpoint on rerun.
With accumulation 8, this example commits every 800 microbatches, plus the last group before validation.
After an interruption during validation the trainer replays validation from that final boundary.
"""
import json
import os
from pathlib import Path
import runpy
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import overlay  # noqa: E402

sys.path.insert(0, overlay.OFFICIAL_ROOT)


def main():
    sys.dont_write_bytecode = True
    import torch
    if os.environ.get('SPATEX_CKPT_BLOCKS', '1') == '1':
        overlay.apply_block_checkpointing()
    frac = os.environ.get('SPATEX_MEM_FRACTION')
    if frac and torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(float(frac), 0)
    seg = int(os.environ.get('SPATEX_SEGMENT_EPOCHS', '0'))
    every = int(os.environ.get('SPATEX_CHECKPOINT_EVERY_STEPS', '0'))
    if every < 0:
        raise ValueError('SPATEX_CHECKPOINT_EVERY_STEPS must be non-negative')
    completed = 0

    def after_epoch():
        nonlocal completed
        if seg > 0:
            completed += 1
            if torch.cuda.is_available():
                print('SEGMENT peak_allocated_MiB=%.1f peak_reserved_MiB=%.1f' % (
                    torch.cuda.max_memory_allocated() / 2 ** 20, torch.cuda.max_memory_reserved() / 2 ** 20),
                    flush=True)
            if completed >= seg:
                print('SEGMENT_DONE epochs=%d' % completed, flush=True)
                raise SystemExit(0)

    sys.argv = ['src/training/train.py'] + sys.argv[1:]
    config = Path(sys.argv[1])/'config.json' if len(sys.argv) > 1 else None
    ranks = (json.loads(config.read_bytes()).get('single_device_ddp_ranks', 0)
             if config is not None and config.is_file() else 0)
    if every or ranks:
        from mid_epoch import run_official
        return run_official(overlay.OFFICIAL_ROOT, every, after_epoch)

    if seg > 0:
        from src.helpers import utils
        original = utils.save_graph

        def save_graph(*args, **kwargs):
            original(*args, **kwargs)
            after_epoch()

        utils.save_graph = save_graph
    runpy.run_module('src.training.train', run_name='__main__', alter_sys=True)


if __name__ == '__main__':
    main()
