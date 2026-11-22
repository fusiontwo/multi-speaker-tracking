from copy import deepcopy
import pytest
from experiments.mmar_direct import inference_rows, PLAN_FIELDS


def test_inference_plan_excludes_answer_and_reasoning():
    metadata=[dict(id='annotation-id',audio_path='./audio/edited_clip.wav',question='What is heard?',
        choices=['speech','music'],answer='speech',thinking='private annotation',cue=['voice'],rubric=['label'])]
    manifest=[dict(id='annotation-id',audio_path='data_external/mmar/audio/edited_clip.wav',
        sha256='a'*64,duration_seconds=12.)]
    rows=inference_rows(metadata,manifest)
    assert set(rows[0])==PLAN_FIELDS
    assert rows[0]['audio_path'].endswith('edited_clip.wav')
    altered=deepcopy(metadata);altered[0].update(answer='music',thinking='changed',cue=['changed'])
    assert inference_rows(altered,manifest)==rows
    with pytest.raises(ValueError,match='duration'):
        inference_rows(metadata,[dict(manifest[0],duration_seconds=0.0)])
    with pytest.raises(ValueError,match='Duplicate'):
        inference_rows(metadata+metadata,manifest)
    with pytest.raises(ValueError,match='ID sets'):
        inference_rows(metadata,[dict(manifest[0],id='different')])


def test_bootstrap_uses_video_identity_across_url_forms():
    from experiments.mmar_direct_analysis import source_group
    urls=['https://www.youtube.com/watch?v=example&list=abc',
          'https://youtube.com/shorts/example?feature=share',
          'https://youtu.be/example?t=4']
    assert {source_group({'url':url}) for url in urls}=={'youtube:example'}
    assert source_group({'url':'https://www.bilibili.com/video/BV123/?spm=test'})=='www.bilibili.com/video/BV123'
