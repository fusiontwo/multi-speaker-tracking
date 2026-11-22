"""Reject smoke/oracle fixture scores as supervised checkpoint selection data."""


def require_session0_asr(result):
    if result.get('status') != 'completed_original_session0_ASR_validation':
        raise ValueError('Actual complete session0 ASR validation required')
    if result.get('complete_session0') is not True or result.get('utterances') != 544:
        raise ValueError('All 544 original session0 utterances are required')
    if result.get('checkpoint_kind') not in ('spatialnet_supervised_epoch', 'spatialnet_averaged'):
        raise ValueError('Software-contract checkpoints cannot select training epochs')
    if result.get('selection_policy') not in ('corrected_dev_min', 'author_cumulative_ordered_grid'):
        raise ValueError('Explicit decoder selection policy required')
