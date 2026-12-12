"""Verify newly crossed full-RIR windows against upstream PRA and released spatial controls."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import jax
import numpy as np
import pyroomacoustics as pra

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase_crossed_rooms import ROOM_ID_BASE, dry_key
from phase_compact_ism import fast_room
from phase_pipeline_stream import material_draw, rt60
from phase_reverb_ladder import exact_direct
from phase_pipeline_data import convolution, wave_stats
from phase_physical_audit import phase_direction
from phase_room_cache import unpack
from phase_shuffle_train import R, read_crop


def run(cache, out):
    loader, hp_module, _, utils = R.import_official()
    hp = hp_module.HParams()
    encoder = loader.load_model(checkpoint_path=Path(R.tb.CKPT), hparams=hp)
    predict = jax.jit(lambda x, m: encoder(x, m, train=False)[0])
    feat = jax.jit(lambda x: utils.get_mag_phase_features(x, hparams=hp))
    rows = []
    files = R.libri_files("train-clean-100")
    blocks = unpack(cache / "block-0.npz")
    for physical in range(8):
        pairs = blocks[4 * physical : 4 * physical + 4]
        seed = ROOM_ID_BASE + physical
        _, rec = fast_room(seed)
        material = material_draw(
            seed, rec["dims"], rec["e_abs"], decay_scale=rec["decay_scale"]
        )
        for virtual, mics, positions, filters in pairs:
            for k, (position, h) in enumerate(zip(positions, filters, strict=True)):
                src = 2 * (virtual % 4) + k
                if physical in (0, 7):
                    ref = pra.ShoeBox(
                        rec["dims"],
                        fs=R.FS,
                        materials=material,
                        max_order=rec["order_used"],
                    )
                    ref.add_source(position)
                    ref.add_microphone_array(rec["mics"].T)
                    ref.compute_rir()
                    for ir, expected in zip(h, ref.rir):
                        linear = np.pad(
                            expected[0], (0, max(0, len(ir) - len(expected[0])))
                        )
                        np.testing.assert_array_equal(
                            ir, linear[: len(ir)].astype("f2")
                        )
                slot = 2 * virtual + k
                dry, utt, offset = read_crop(dry_key(slot), files)
                wave = convolution(dry, h)
                xyz = mics - mics.mean(0)
                x = feat(wave[None])
                prob = np.asarray(predict(x, R.mpe_batch(xyz[None]).astype("f4")))[0]
                _, truth = R.source_targets(position[None] - mics.mean(0))
                d = exact_direct(rec["dims"], mics, position, h.shape[1])
                cutoff = int(
                    np.ceil(
                        40
                        + np.linalg.norm(mics - position, axis=1).min() * R.FS / 343
                        + 0.05 * R.FS
                    )
                )
                energy = lambda v: np.square(v.astype("f8")).sum()
                err = lambda az: float(abs((az - truth[0, 0] + 180) % 360 - 180))
                stats = wave_stats(wave, xyz)
                rows.append(
                    dict(
                        room=physical,
                        position=src,
                        channels=len(mics),
                        utterance=utt,
                        offset=offset,
                        room_dims=rec["dims"].tolist(),
                        array_diameter=rec["diam"],
                        t20=rt60(h),
                        target_t60=rec["rt60"],
                        wall_absorption=[
                            float(v.absorption_coeffs[0]) for v in material.values()
                        ],
                        length=h.shape[1],
                        source_distance=truth[0, 2],
                        drr_db=float(10 * np.log10(energy(d) / energy(h - d))),
                        early_to_late_db=float(
                            10
                            * np.log10(
                                energy(h[:, :cutoff])
                                / max(energy(h[:, cutoff:]), 1e-30)
                            )
                        ),
                        release_error=err(int(prob[:37].argmax()) * 10 - 180),
                        release_emit=int(prob.argmax()) != 37,
                        srp_error=err(phase_direction(np.asarray(x), xyz[None])[0]),
                        rir_sha256=hashlib.sha256(h.tobytes()).hexdigest(),
                        **stats,
                    )
                )
    out.write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    run(a.cache, a.output)
