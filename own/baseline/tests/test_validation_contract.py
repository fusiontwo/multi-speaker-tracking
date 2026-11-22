import pytest
from evaluation.validation_contract import require_session0_asr


def test_reject_incomplete_and_software_fixture_epoch_selection():
    complete = dict(status='completed_original_session0_ASR_validation', complete_session0=True,
        utterances=544, checkpoint_kind='spatialnet_supervised_epoch', selection_policy='corrected_dev_min')
    require_session0_asr(complete)
    for changes in [dict(status='diagnostic_contract_only'), dict(complete_session0=False),
            dict(utterances=20), dict(checkpoint_kind='spatialnet_supervised_contract'),
            dict(selection_policy=None)]:
        with pytest.raises(ValueError):
            require_session0_asr(dict(complete, **changes))
