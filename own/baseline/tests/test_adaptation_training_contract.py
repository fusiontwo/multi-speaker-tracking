import json
import pytest
from evaluation.io import digest
from baselines.mca_dcf_ds.train_adaptation import checkpoint_contract


def test_teacher_contract_rejects_student_copy_and_adaptation_leakage(tmp_path):
    student=tmp_path/'student.pt';teacher=tmp_path/'teacher.pt';manifest=tmp_path/'teacher.json'
    student.write_bytes(b'student');teacher.write_bytes(b'teacher')
    d=dict(checkpoint_sha256=digest(teacher),training_role='single_speaker_training_set_simulation_teacher',
        training_data_source='source',training_recording_ids=['training'],source_references=['reference'],
        checkpoint_format='author_nsd_model_and_configs')
    manifest.write_text(json.dumps(d))
    assert checkpoint_contract(student,teacher,manifest,{'source_recording':'evaluation'})==d
    with pytest.raises(ValueError):checkpoint_contract(teacher,teacher,manifest,{'source_recording':'evaluation'})
    with pytest.raises(ValueError):checkpoint_contract(student,teacher,manifest,{'source_recording':'training'})
    teacher.write_bytes(b'changed')
    with pytest.raises(ValueError):checkpoint_contract(student,teacher,manifest,{'source_recording':'evaluation'})
