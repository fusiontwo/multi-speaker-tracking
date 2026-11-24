def test_ami_stereo_recorder_uses_original_kaldi_first_channel(tmp_path):
    import numpy as np
    import soundfile as sf
    from common.file_hash import sha256_file
    from scripts.prepare_dover_original_ami import train_audio

    recording = np.array([[-32000, 17], [0, 512], [32000, -731]], dtype="int16")
    original = tmp_path/"reference.wav"
    sf.write(original, recording, 16000, subtype="PCM_16")
    sha = sha256_file(original)

    def fetch(_, dst):
        dst.write_bytes(original.read_bytes())

    r = train_audio("meeting", tmp_path, url="test-audio", download=fetch, expected_sha=sha)
    y, fs = sf.read(tmp_path/"meeting.flac", dtype="int16")
    assert fs == 16000 and np.array_equal(y, recording[:, 0])
    assert r["source_channels"] == 2 and r["source_samples_different_from_first_channel"] == 3
    assert r["wav_sha256"] == sha
