"""SPATEX fixed-4 training compatibility overlay (outside the official tree).

The official tree (.artifacts/src/spatex @ 9d0cd2d5) is imported unchanged; this module only re-binds, at run time,
DeFTANblock.forward_multichannel so that, in a grad-enabled training forward, each DeFTAN block is run under
torch.utils.checkpoint (non-reentrant, RNG state preserved). The block's own code is called unchanged inside the
checkpoint, so the forward values are identical and the backward recomputes the same ops (same dropout masks) instead
of keeping the block's intermediate activations alive.

Nothing else is changed: model, loss, optimiser, AMP, data, seeds, accumulation and checkpoint format are the official
ones. With the overlay off (SPATEX_CKPT_BLOCKS=0) the module is a no-op.
"""
import os
import sys

OFFICIAL_ROOT = os.environ.get('SPATEX_OFFICIAL_ROOT', '/home/yereum/speech-official-XyMSS1/src/spatex')

_APPLIED = {'blocks': False}


def apply_block_checkpointing():
    """Re-bind DeFTANblock.forward_multichannel to a checkpointed call of the original."""
    if OFFICIAL_ROOT not in sys.path:
        sys.path.insert(0, OFFICIAL_ROOT)
    import torch
    import torch.utils.checkpoint as cp
    from src.training import network_DeFTAN2 as nd

    if _APPLIED['blocks']:
        return
    original = nd.DeFTANblock.forward_multichannel

    def forward_multichannel(self, x, mic_mask, coattention=True):
        if self.training and torch.is_grad_enabled():
            return cp.checkpoint(original, self, x, mic_mask, coattention,
                                 use_reentrant=False, preserve_rng_state=True)
        return original(self, x, mic_mask, coattention=coattention)

    forward_multichannel.__wrapped__ = original
    nd.DeFTANblock.forward_multichannel = forward_multichannel
    _APPLIED['blocks'] = True


def remove_block_checkpointing():
    from src.training import network_DeFTAN2 as nd
    f = nd.DeFTANblock.forward_multichannel
    if getattr(f, '__wrapped__', None) is not None:
        nd.DeFTANblock.forward_multichannel = f.__wrapped__
    _APPLIED['blocks'] = False
