from baselines.spatiospectral_diarization.paper_libricss import database


def test_reference_turns_are_excluded_from_default_diarization_input():
    session = {"session": "room", "recordings": [{"audio_paths": ["observation.wav"]}]}
    expected = database(session)
    session["utterances"] = [{"speaker": "gold_id", "start": 1., "end": 1.5}]
    assert database(session) == expected
    blind = expected["datasets"]["libricss"]["room"]
    assert blind["speaker_id"] == blind["onset"]["original_source"] == blind["num_samples"]["original_source"] == []
    replay = database(session, author_reference=True)["datasets"]["libricss"]["room"]
    assert replay["speaker_id"] == ["gold_id"]
    assert replay["onset"]["original_source"] == [16000]
    assert replay["num_samples"]["original_source"] == [8000]
