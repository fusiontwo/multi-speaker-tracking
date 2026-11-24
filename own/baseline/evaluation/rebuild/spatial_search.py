"""Count the released TDOA peak search space without enumerating its elements."""

import argparse
import json
import math
from pathlib import Path
from types import FunctionType, SimpleNamespace

from baselines.spatiospectral_diarization.run import audio, load
from evaluation.rebuild.spatial_identity import cohort


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("manifest", "roster", "output"):
        p.add_argument(k, type=Path)
    args = p.parse_args()
    model = load(True)
    from spatiospectral_diarization import spatio_spectral_pipeline as author

    original = author.get_position_candidates
    rows = {}
    # Search products feed only per-frame position selection. Neither selected
    # positions nor the product loop update any subsequent frame's GCC buffer.
    for sid, (_, rec) in cohort(args.manifest, args.roster):
        counts = []

        def count_product(*sets):
            counts.append(math.prod(map(len, sets)))
            return ()

        probe = FunctionType(
            original.__code__,
            original.__globals__
            | {"itertools": SimpleNamespace(product=count_product)},
            original.__name__,
            original.__defaults__,
            original.__closure__,
        )
        x = model.normalize_recording(audio(rec["audio_paths"], 180))
        vad = model.apply_vad(x)
        features = model.stft_gcc(x)
        empty = probe(
            features,
            vad,
            author.get_dominant_time_frequency_mask(features),
            **model.tdoa_settings,
        )
        if len(counts) != len(empty) or any(c for _, c in empty):
            raise ValueError("Probe changed the registered candidate counting unit")
        rows[sid] = dict(
            active_frames=len(counts),
            total_combinations=sum(counts),
            max_one_frame=max(counts, default=0),
            frame_combinations=[
                [int(frame), n] for (frame, _), n in zip(empty, counts)
            ],
        )
        print(sid, len(counts), sum(counts), max(counts, default=0), flush=True)
    args.output.write_text(
        json.dumps(
            dict(
                definition="Exact sizes of the author's Cartesian GCC peak products before triangle-consistency rejection. No diarization outputs are taken from this diagnostic.",
                meetings=rows,
            ),
            separators=(",", ":"),
        )
    )


if __name__ == "__main__":
    main()
