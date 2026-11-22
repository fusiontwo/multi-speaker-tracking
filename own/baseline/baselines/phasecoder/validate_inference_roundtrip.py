"""Check the supervised checkpoint at the WAV/geometry inference boundary."""
import json
from pathlib import Path
import tempfile
from unittest.mock import patch

import numpy as np
import soundfile as sf

from baselines.phasecoder import infer_supervised, train, validate_training
from phasecoder_jax import checkpoint_utils


def compare(root, checkpoint, model):
    row = train.read_manifest(checkpoint.parent/"distractors.json", "distractors")["dev"][0]
    with np.load(row["file"]) as samples:
        wave = samples["wave"]
        positions = samples["positions_m"][0]
    wav = root/"fixture.wav"
    geometry = root/"geometry.json"
    predictions = root/"predictions.npz"
    sf.write(wav, np.concatenate([wave[0], wave[0,:27]]), 16000, subtype="FLOAT")
    geometry.write_text(json.dumps(dict(positions_m=positions.tolist(), source="Contract test coordinates")))
    mpe = train.phasecoder_model.arbitrary_mic_geometry_embeddings(positions)
    expected = checkpoint_utils.eval_step(model, train.utils.get_mag_phase_features(wave), mpe)
    receipt = infer_supervised.infer(checkpoint, wav, geometry, predictions)
    with np.load(predictions) as output:
        for name, values in zip(("azimuth","distance","elevation","embedding"), expected, strict=True):
            np.testing.assert_array_equal(output[name], np.asarray(values))
        assert output["start_samples"].tolist() == [0] and receipt["omitted_tail_samples"] == 27
    return receipt


def main():
    with tempfile.TemporaryDirectory(dir="/dev/shm") as temp:
        original_write = train.write_state
        proof = []

        def compare_after_write(path, objects, metadata):
            original_write(path, objects, metadata)
            if metadata["protocol"]["stage"] == "distractors":
                proof.append(compare(Path(temp), path, objects["net"]))

        with patch.object(train, "write_state", compare_after_write):
            validate_training.main()
        assert len(proof) == 1
        print(json.dumps(dict(reloaded_heads_and_embedding_bitwise_equal=True,
                              fixture=proof[0], performance_evaluation=False)))


if __name__ == "__main__":
    main()
