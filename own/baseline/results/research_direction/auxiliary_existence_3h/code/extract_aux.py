"""Process only one-second candidate crops in memory. Keep public features and reference evidence in separate tables."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import io
from pathlib import Path
import struct
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter
import pandas as pd
import soundfile as sf
import numpy as np
import json
from auxlib import BASE, FS, OUT, STEMS, TMP, manifests, read, save
from blind_features import acoustic, spatial, Embeddings
from witness import classify, PAD
from signals import stft
from reference import activity, normalized
from ownership import attributes, scores

from stream_io import slice_audio, raw_block, beam_pair


def old_owners(env, context, coverage, silent):
    x = context[PAD : PAD + FS] * 32768
    z = stft(x)[8:104, :, :100]
    bank = np.log1p(
        np.sqrt((abs(z.transpose(1, 0, 2)) ** 2).reshape(x.shape[1], 12, 8, 25, 4).mean((2, 4)))
    )
    results = []
    for h in range(-3, 4):
        a = normalized(env[..., max(0, h) : 25 + min(0, h)])
        s = normalized(bank[..., max(0, -h) : 25 + min(0, -h)])
        results.append(np.einsum("bft,kft->bk", a, s) / 12)
    mat = np.max(results, axis=0)
    v = np.sort(mat, axis=1)
    best = mat.argmax(1)
    y = np.where((v[:, -1] >= 0.35) & (v[:, -1] - v[:, -2] >= 0.08) & (coverage[best] >= 0.2), best, -2)
    if coverage.max() >= 0.55 and (coverage > 0.10).sum() == 1:
        y[0] = coverage.argmax()
    if silent:
        y[:] = -1
    return y


class Reference:
    def __init__(self, row, raw, mapping):
        self.row = row
        ordered = sorted(raw["utterances"], key=lambda u: u["start"])
        names = list(dict.fromkeys(u["speaker"] for u in ordered))
        n = sf.info(row["raw"][0]).frames // FS
        grid, _, paths, _, _ = activity(raw, n)
        self.cover = grid.mean(1)
        self.silence = grid.any(2).sum(1) < 10
        self.simultaneous = (grid.sum(2) >= 2).mean(1)
        self.grid = grid
        if row["dataset"] == "libricss":
            self.mapped = [mapping["speaker_to_stem_channel"][k] for k in names]
            self.paths = [mapping["audio_path"]]
        else:
            self.mapped = None
            self.paths = [paths.get(i) for i in range(len(names))]
        self.available = all(p and Path(p).is_file() for p in self.paths)

    def interval(self, b):
        if not self.available:
            return None
        if self.mapped is not None:
            if (b + 1) * FS > self.row["ref_frames"]:
                return None
            return slice_audio(self.paths[0], b * FS - PAD, FS + 2 * PAD, self.mapped)
        return np.column_stack([slice_audio(p, b * FS - PAD, FS + 2 * PAD)[:, 0] for p in self.paths])


def label(ref, b, raw, wave, ctx, env=None):
    if ctx is None:
        return dict(label="UNVERIFIABLE", reason="missing reference interval", legacy_distinct=False)
    is_ct = ref.row["dataset"] == "notsofar"
    z = classify(raw[:, 0], wave, ctx, ref.cover[b], mode="close_talk" if is_ct else "playback")
    if is_ct:
        # Cross-recording pickup can mimic identity. Require the independently validated conditional-nearfield ranking.
        v = attributes(stft(wave * 32768), stft(ctx[PAD : PAD + FS] * 32768))
        sc = scores(v, "conditional_near")
        best = sc.argmax(-1)
        val = np.sort(sc, axis=-1)
        gap = (val[:, -1] - val[:, -2]) / np.maximum(val[:, -1], 1.0e-6)
        z.update(
            ct_primary=int(best[0]),
            ct_aux=int(best[1]),
            ct_primary_margin=float(gap[0]),
            ct_aux_margin=float(gap[1]),
        )
        if z["label"] in ["DISTINCT", "LEAKAGE"] and (
            list(best) != [z["primary_owner"], z["aux_owner"]] or min(gap) < 0.85
        ):
            z.update(label="UNVERIFIABLE", reason="independent close-talk ownership check inconclusive")
    p, q = z.get("primary_owner", -1), z.get("aux_owner", -1)
    if z["label"] == "DISTINCT":
        overlap = float((ref.grid[b, :, p] & ref.grid[b, :, q]).mean())
        if overlap < 0.20:
            z.update(label="UNVERIFIABLE", reason="owners switch within block without 200 ms overlap")
    z["reference_kind"] = "near-field proxy" if is_ct else "mapped playback stems"
    z["annotated_overlap_s"] = float(ref.simultaneous[b])
    if env is not None and not is_ct:
        i, j = old_owners(env, ctx, ref.cover[b], ref.silence[b])
        z.update(
            legacy_primary=int(i), legacy_aux=int(j), legacy_distinct=bool(min(i, j) >= 0 and i != j)
        )
    return z


def process(sid, group, row, raw_meta, map_row, packet=None):
    ref = Reference(row, raw_meta, map_row)
    features = []
    labels = []
    wavs = []
    maxenv = 0
    start = perf_counter()
    if packet is None and Path(row["cache_env"]).exists():
        with np.load(row["cache_env"]) as c:
            cache = c["env"]
    else:
        cache = None
    for i, entry in enumerate(group.itertuples()):
        b = entry.block
        raw = raw_block(row, b)
        ctx = ref.interval(b)
        if packet is None:
            ys, e = beam_pair(raw)
            if cache is not None:
                err = float(np.max(abs(e - cache[b])))
                assert err <= 0.008, (sid, b, err)
                maxenv = max(err, maxenv)
            pairs = [("directional", ys, e, 0, 1)]
        else:
            assert b == packet["blocks"][i]
            pairs = [
                (model, packet[k][i].T, None, *packet[k + "_slots"][i])
                for model, k in [("SpatialNet", "spatial"), ("MCA-local", "mc")]
            ]
        for model, wave, env, slot_p, slot_q in pairs:
            idrow = dict(
                id=entry.candidate + "|" + model,
                candidate=entry.candidate,
                dataset=row["dataset"],
                session=sid,
                block=b,
                model=model,
                split=entry.split,
                parent=entry.parent,
                condition=entry.condition,
                official=entry.official,
                purged_keep=entry.purged_keep,
                primary_slot=int(slot_p),
                aux_slot=int(slot_q),
            )
            if not np.isfinite(wave).all():
                labels.append(idrow | dict(label="UNVERIFIABLE", reason="no second native output"))
                continue
            # The verifier only receives the microphone block and the two estimated waveform crops.
            f = acoustic(wave) | spatial(raw, wave)
            features.append(idrow | f)
            wavs.append(wave)
            labels.append(idrow | label(ref, b, raw, wave, ctx, env))
    if wavs:
        with TemporaryDirectory(dir=TMP) as t:
            emb = Embeddings(t).batch(wavs)
        for f, voice in zip(features, emb, strict=True):
            f.update(voice)
    kind = "beam" if packet is None else "models"
    folder = TMP / "tables" / kind
    folder.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(features).to_csv(folder / (sid + "_f.csv"), index=False)
    pd.DataFrame(labels).to_csv(folder / (sid + "_l.csv"), index=False)
    receipt = dict(
        session=sid,
        candidates=len(group),
        outputs=len(features),
        unavailable=len(labels) - len(features),
        wall_s=perf_counter() - start,
        reference_available=ref.available,
        max_legacy_envelope_error=maxenv,
    )
    if packet is not None:
        receipt.update(
            native_windows=int(packet["windows"]),
            raw_roundtrip=float(packet["roundtrip"]),
            spatial_forward_s=float(packet["model_s"][0]),
            mc_nsd_forward_s=float(packet["model_s"][1]),
            native_feature_sha=str(packet["frontend_sha"]),
        )
    save(folder / (sid + ".json"), receipt)


META = {}
MAPPING = {}
RECS = {}


def beam_item(part):
    sid, group = part
    return process(sid, group, RECS[sid], META[RECS[sid]["dataset"], sid], MAPPING.get(sid))


def main(stage):
    global META, MAPPING, RECS
    META = manifests()
    MAPPING = {r["session"]: r for r in map(json.loads, STEMS.open())}
    RECS = read(OUT / "recordings.json")
    anchors = pd.read_csv(OUT / "anchors.csv")
    TMP.mkdir(parents=True, exist_ok=True)
    if stage == "beam":
        with ProcessPoolExecutor(4) as pool:
            list(pool.map(beam_item, anchors.groupby("session", sort=True)))
    elif stage == "models":
        with (TMP / "model_errors.log").open("w") as err:
            worker = subprocess.Popen(
                [str(BASE / ".venv-gpu/bin/python"), str(Path(__file__).with_name("model_pairs.py"))],
                stdout=subprocess.PIPE,
                stderr=err,
            )
            done = 0
            try:
                while header := worker.stdout.read(8):
                    size = struct.unpack("<Q", header)[0]
                    buf = worker.stdout.read(size)
                    assert len(buf) == size
                    with np.load(io.BytesIO(buf)) as p:
                        packet = dict(p)
                    sid = str(packet["session"])
                    frame = anchors[(anchors.session == sid) & anchors.extra_models]
                    process(sid, frame, RECS[sid], META["libricss", sid], MAPPING[sid], packet)
                    done += len(frame)
            finally:
                worker.stdout.close()
                rc = worker.wait()
            if rc:
                raise RuntimeError(
                    "Native worker failed: " + (TMP / "model_errors.log").read_text()[-2400:]
                )
            assert done == anchors.extra_models.sum()
    else:
        for suffix, name in [("f", "features"), ("l", "labels")]:
            ps = sorted((TMP / "tables").glob("*/*_" + suffix + ".csv"))
            data = pd.concat([pd.read_csv(p) for p in ps], ignore_index=True)
            assert data.id.is_unique
            if name == "labels":
                assert len(data) == len(anchors) + 2 * anchors.extra_models.sum()
                d = data.query("model=='directional' and dataset=='libricss' and official=='test'")
                assert d.legacy_distinct.sum() == 809, (d.legacy_distinct.sum(), len(d))
            data.sort_values("id").to_csv(OUT / (name + ".csv"), index=False)
        save(
            OUT / "extraction.json",
            {
                k: [read(p) for p in sorted((TMP / "tables" / k).glob("*.json"))]
                for k in ["beam", "models"]
            },
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["beam", "models", "join"])
    main(p.parse_args().stage)
