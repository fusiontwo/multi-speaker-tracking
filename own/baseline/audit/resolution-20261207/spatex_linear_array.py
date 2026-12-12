"""Measure front/back ambiguity on the native four-microphone line and match it to saved decisions."""
import hashlib
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here))
from spatex_arrival import peak
from spatex_crossed_scenes import capture, ds, s


def digest(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def relative_change(a, b):
    n = max(a.shape[-1], b.shape[-1])
    def pad(x):
        return np.pad(x.astype(np.float64), ((0, 0), (0, n - x.shape[-1])))
    a, b = pad(a), pad(b)
    return float(np.linalg.norm(a - b) / np.linalg.norm(a))


def mirror_control(renderer, xyz, dry, angle, room):
    bearings = [angle, (180-angle) % 360, (-angle) % 360]
    records = {}
    for layout in ("linear", "off_line"):
        positions = xyz.clone()
        if layout == "off_line":
            positions[2, 1] += .04
        full, direct = renderer(bearings, mic_xyz=positions, **room)
        waves = [ds.spatialize_source(dry, a, rir=h).numpy() for a, h in zip(bearings, full, strict=True)]
        records[layout] = dict(microphones=positions.tolist(), direct_mirror=relative_change(*direct[:2]),
            rir_mirror=relative_change(*full[:2]), wave_mirror=relative_change(*waves[:2]),
            direct_other=relative_change(direct[0], direct[2]), wave_other=relative_change(waves[0], waves[2]),
            wave_sha256=[digest(x) for x in waves])
    return dict(angles=bearings, dry_sha256=digest(dry), layouts=records)


def main():
    import pyroomacoustics as pra
    torch.set_num_interop_threads(1)
    cfg = s.read(s.CFG)
    manifest = s.read(s.HERE/"preflight.json")
    torch.set_num_threads(manifest["renderer_threads"])
    assert pra.constants.get("num_threads") == manifest["renderer_threads"]
    renderer = ds._generate_room_rirs
    out = {}
    for split, key, part, seed in (("train","gate","train",230), ("dev","validation","val",42)):
        dataset = ds.LibriSpeechTSEDataset(**cfg[part+"_data"],random_seed=seed,return_source_components=True)
        dataset.set_epoch(0)
        scored_path = here/"spatex-crossed-scenes"/f"{split}_room-{split}_speech.json"
        scored = s.read(scored_path)
        rows, controls = [], []
        for i, (receipt, origin) in enumerate(zip(manifest["sets"][key]["rows"],scored["origins"],strict=True)):
            native = {}
            def with_direct(angles, **kwargs):
                assert not kwargs["return_direct"]
                room = dict(kwargs, return_direct=True)
                full, direct = renderer(angles, **room)
                native.update(direct=direct, room=room)
                return full
            with patch.object(ds, "_generate_room_rirs", with_direct):
                draw = capture(dataset, i, receipt)
            assert draw["angles"] == origin["actual_azimuths"]
            assert [digest(x) for x in draw["rir"]] == origin["rir_sha256"]
            direct = native["direct"][:2]
            lags = [peak(x) for x in direct]
            rows.append(dict(scene=i, bearings=draw["angles"], direct_end_lags=lags, distinct_lags=lags[0]!=lags[1],
                             rir_sha256=origin["rir_sha256"], direct_sha256=[digest(x) for x in direct]))
            if i == 0:
                room = native["room"].copy()
                xyz = room.pop("mic_xyz")
                assert torch.count_nonzero(xyz[:,1:]) == 0
                # Fixed bearings and equal source distances; the two opposite sides of the array are sampled symmetrically.
                controls.append(mirror_control(renderer, xyz, draw["dry"][0], 37 if split=="train" else 58, room))
        strata = {}
        recorded = scored["results"].copy()
        evidence = [dict(path=str(scored_path.relative_to(here)), sha256=s.sha(scored_path))]
        if split == "dev":
            room_path = here/"spatex-room-resampling/dev-304.json"
            resampled = s.read(room_path)
            quiet = [r for r in resampled["rows"] if r["quiet_target"] is not None]
            recorded["resampled_rooms_adam_3400"] = dict(rows=quiet, quiet=resampled["quiet"])
            evidence.append(dict(path=str(room_path.relative_to(here)), sha256=s.sha(room_path)))
        for model, result in recorded.items():
            assert len(result["rows"]) == 32 and all(r["quiet_target"] is not None for r in result["rows"])
            stats = {}
            for flag in (True,False):
                group = [r for r in result["rows"] if rows[r["scene"]]["distinct_lags"] == flag]
                stats["different" if flag else "same"] = dict(requests=len(group), quiet_hits=sum(r["quiet_correct"] for r in group),
                    both_directions=sum(r["joint"] for r in group))
            assert sum(x["quiet_hits"] for x in stats.values()) == result["quiet"]
            strata[model] = stats
        out[split] = dict(rows=rows, decisions=strata, evidence=evidence, controls=controls)
    s.dump(here/"spatex-linear-array.json", dict(native_source_sha256=s.sha(Path(ds.__file__)), splits=out))


if __name__ == "__main__":
    main()
