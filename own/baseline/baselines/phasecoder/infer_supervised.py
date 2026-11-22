"""Run a locally trained supervised encoder on a real native-clock waveform."""
import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf
from flax import nnx
from baselines.phasecoder.train import checksum, model_hparams, phasecoder_model, restore, utils
from phasecoder_jax import checkpoint_utils


def infer(weights, audio, geometry, output):
    xyz = json.loads(geometry.read_text())
    positions = np.asarray(xyz["positions_m"], dtype=np.float64)
    if not xyz["source"].strip() or not np.isfinite(positions).all():
        raise ValueError("Missing geometry source or invalid coordinates")
    model = phasecoder_model.PhasecoderModel(nnx.Rngs(params=0), model_hparams.HParams())
    metadata = restore(weights, {"net":model})
    mic = phasecoder_model.arbitrary_mic_geometry_embeddings(positions)
    if not np.isfinite(mic).all():
        raise ValueError("Unsupported microphone geometry")
    heads = {name:[] for name in ("azimuth", "distance", "elevation", "embedding")}
    starts = []
    with sf.SoundFile(audio) as stream:
        if stream.samplerate != 16000 or positions.shape != (stream.channels,3) or not 3<=stream.channels<=8:
            raise ValueError("Expected ordered 3–8 microphones and native 16 kHz audio")
        frames = len(stream)
        for start in range(0,frames-3999,4000):
            x = stream.read(4000, dtype="float32", always_2d=True)
            features = utils.get_mag_phase_features(x[None])
            values = checkpoint_utils.eval_step(model, features, mic)
            for key,val in zip(heads, values, strict=True):
                arr = np.asarray(val)[0]
                if not np.isfinite(arr).all():
                    raise ValueError(f"Nonfinite {key} on sample {start}")
                heads[key].append(arr)
            starts.append(start)
    if not starts:
        raise ValueError("Need at least one complete 250 ms waveform")
    if output.suffix != ".npz" or output.resolve() in (weights.resolve(),audio.resolve(),geometry.resolve()):
        raise ValueError("Expected a distinct .npz prediction destination")
    info = dict(source="paper-based local supervised encoder",stage=metadata["protocol"]["stage"],
                step=metadata["step"],weights_sha256=checksum(weights),input_sha256=checksum(audio),
                geometry_sha256=checksum(geometry),omitted_tail_samples=frames%4000)
    output.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(output, start_samples=starts, metadata=json.dumps(info), **{k:np.stack(v) for k,v in heads.items()})
    return info


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ("weights","audio","geometry","output"):
        parser.add_argument("--"+k,type=Path,required=True)
    args=parser.parse_args()
    print(json.dumps(infer(args.weights,args.audio,args.geometry,args.output),indent=2))


if __name__=="__main__":main()
