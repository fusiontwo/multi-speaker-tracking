import pytest
from evaluation.run import validate_prediction_provenance


def test_statistical_model_requires_code_instead_of_fabricated_checkpoint():
    pred=dict(status='completed',run_id='measured',model_kind='statistical_without_checkpoint')
    with pytest.raises(ValueError,match='SHA256'):validate_prediction_provenance(pred)
    pred['algorithm_sha256']='a'*64
    validate_prediction_provenance(pred)
    pred['checkpoint_sha256']='fabricated'
    with pytest.raises(ValueError,match='invent'):validate_prediction_provenance(pred)


def test_learned_prediction_still_requires_checkpoint():
    with pytest.raises(ValueError,match='Checkpoint'):
        validate_prediction_provenance(dict(status='completed',run_id='missing'))
