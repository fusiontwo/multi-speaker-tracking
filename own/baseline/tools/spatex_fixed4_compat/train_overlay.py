"""Run the official SPATEX trainer (src.training.train, unchanged) with the block-checkpointing overlay.

Usage (cwd = official tree root): python -I train_overlay.py <exp_dir> [official train.py arguments]
Environment:
  SPATEX_CKPT_BLOCKS=1          apply overlay.apply_block_checkpointing() (default 1)
  SPATEX_MEM_FRACTION=0.711     torch.cuda.set_per_process_memory_fraction (L lease cap 11.0 GiB of 15.47 GiB)
  SPATEX_SEGMENT_EPOCHS=N       leave cleanly (exit code 0) after N epochs of this process have been checkpointed
                                (the exit happens after the official save_checkpoint + save_graph of that epoch)
Everything else (arguments, config, data, seeds, optimiser, AMP, accumulation, checkpoint format, resume via
--start_epoch) is the official trainer's.
"""
import os
import runpy
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import overlay  # noqa: E402

sys.path.insert(0, overlay.OFFICIAL_ROOT)


def main():
    import torch
    if os.environ.get('SPATEX_CKPT_BLOCKS', '1') == '1':
        overlay.apply_block_checkpointing()
    frac = os.environ.get('SPATEX_MEM_FRACTION')
    if frac and torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(float(frac), 0)
    seg = int(os.environ.get('SPATEX_SEGMENT_EPOCHS', '0'))
    from src.helpers import utils
    if seg > 0:
        original = utils.save_graph
        state = {'n': 0}

        def save_graph(*args, **kwargs):
            original(*args, **kwargs)
            state['n'] += 1
            if torch.cuda.is_available():
                print('SEGMENT peak_allocated_MiB=%.1f peak_reserved_MiB=%.1f' % (
                    torch.cuda.max_memory_allocated() / 2 ** 20, torch.cuda.max_memory_reserved() / 2 ** 20),
                    flush=True)
            if state['n'] >= seg:
                print('SEGMENT_DONE epochs=%d' % state['n'], flush=True)
                raise SystemExit(0)
        utils.save_graph = save_graph
    sys.argv = ['src/training/train.py'] + sys.argv[1:]
    runpy.run_module('src.training.train', run_name='__main__', alter_sys=True)


if __name__ == '__main__':
    main()
