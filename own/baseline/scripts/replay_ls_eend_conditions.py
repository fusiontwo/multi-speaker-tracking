"""Score fixed AMI reference conventions and the published oracle-SAD control on full splits."""
import argparse
from collections import Counter
import json
from pathlib import Path

import h5py
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.signal import resample_poly
import soundfile as sf
import torch

from evaluation.io import digest
from scripts.replay_ls_eend_native import native_components, native_score


def components(gold, hyp):
    # Solve the per-recording speaker assignment on 10 ms cells, keeping overlap.
    counts = gold.astype(np.int32).T @ hyp.astype(np.int32)
    rows, cols = linear_sum_assignment(-counts)
    r, h = gold.sum(1), hyp.sum(1)
    return Counter(reference=int(r.sum()), miss=int(np.maximum(r-h, 0).sum()),
                   fa=int(np.maximum(h-r, 0).sum()),
                   confusion=int(np.minimum(r,h).sum()-counts[rows,cols].sum()))


def score_condition(gold, prob):
    n = max(len(gold), 10*len(prob))
    r = np.zeros((n, gold.shape[1]), dtype=bool)
    r[:len(gold)] = gold
    posteriors = np.zeros((n, prob.shape[1]), dtype=prob.dtype)
    posteriors[:10*len(prob)] = prob.repeat(10, axis=0)
    blind = posteriors > .5
    speech = r.any(axis=1)
    oracle = blind.copy()
    oracle[~speech] = False
    fill = np.flatnonzero(speech & ~blind.any(axis=1))
    oracle[fill, posteriors[fill].argmax(axis=1)] = True
    return dict(blind=components(r,blind), oracle_sad=components(r,oracle),
                overlap_stats=Counter(overlap=int((r.sum(1)>1).sum()),speech=int(speech.sum()),recording=len(gold)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("split", choices=["dev","test"])
    for key in ["data", "receipt", "work", "output"]:
        p.add_argument(key, type=Path)
    a = p.parse_args()
    a.work.mkdir(parents=True, exist_ok=True)
    a.output.mkdir(parents=True, exist_ok=True)
    inputs = json.loads(a.receipt.read_text())
    release, scorer, scorer_path, cfgfile, cfg, data, checkpoint, model = native_components(23)
    sessions = sorted(inputs["rosters"][a.split], reverse=True)
    if len(sessions) != {"test":16,"dev":18}[a.split]:
        raise ValueError("Incomplete original AMI roster")
    hyp = a.work/"hyp"
    hyp.mkdir(exist_ok=True)
    scp, durations, rows = [], [], {}
    archived = json.loads(Path("results/audit_16/ls_native/scores.json").read_text())["sessions"]
    for sid in sessions:
        src = a.data/"audio"/f"{sid}.flac" if a.split == "dev" else Path(".runtime/audit16_ami_mhm_mirror")/f"{sid}.flac"
        expected = inputs["audio"][sid]["flac_sha256"] if a.split == "dev" else archived[sid]["input_sha256"]
        if digest(src) != expected:
            raise ValueError(f"Audio provenance mismatch in {sid}")
        audio, sr = sf.read(src, dtype="float32")
        if sr != 16000 or audio.ndim != 1:
            raise ValueError(src)
        wav = a.work/f"{sid}.wav"
        sf.write(wav, resample_poly(audio,1,2), 8000, subtype="PCM_16")
        scp.append(f"{sid} {wav.resolve()}\n")
        durations.append(f"{sid} {sf.info(wav).duration:.9f}\n")
        feat = release.extract_fbank(str(wav), data["context_recp"], data["feat"]["win_length"], data["feat"]["hop_length"], data["feat_type"], data["subsampling"])
        with torch.inference_mode():
            pred = model.test([feat], [len(feat)], max_nspks=data["max_speakers"]+2)[0][0][:,1:].sigmoid().numpy()
        dest = hyp/f"{sid}.h5"
        tmp = dest.with_suffix(".partial")
        with h5py.File(tmp, "w") as f:
            f.create_dataset("T_hat", data=pred)
        tmp.replace(dest)
        rows[sid] = dict(input_sha256=expected, frames=len(pred), seconds=len(audio)/sr, posterior_sha256=digest(dest))
        if a.split == "test":
            old = Path(".runtime/audit16_ls_native/hyp")/dest.name
            if digest(old) != archived[sid]["batch_h5_sha256"]:
                raise ValueError("Archived prediction changed")
            with h5py.File(old) as f:
                rows[sid]["repeat_bit_disagreements"] = int(np.count_nonzero((pred>.5)!=(f["T_hat"][:]> .5)))
        print(sid, rows[sid], flush=True)

    scores = {}
    for convention in ["only_words","word_and_vocalsounds"]:
        folder = a.work/convention
        folder.mkdir(exist_ok=True)
        segments, speakers = [], []
        for sid in sorted(sessions):
            name = f"{convention}/rttms/{a.split}/{sid}.rttm"
            ref = a.data/name
            if digest(ref) != inputs["reference_sha256"][name]:
                raise ValueError("Changed reference")
            for index, line in enumerate(ref.read_text().splitlines()):
                parts = line.split()
                if parts[1] != sid or parts[0] != "SPEAKER":
                    raise ValueError(ref)
                start, length = float(parts[3]), float(parts[4])
                uid = f"{sid}-{index:06d}"
                segments.append(f"{uid} {sid} {start:.6f} {start+length:.6f}\n")
                speakers.append(f"{uid} {parts[7]}\n")
        for name, lines in [("segments",segments),("utt2spk",speakers),("wav.scp",sorted(scp)),("reco2dur",sorted(durations))]:
            (folder/name).write_text("".join(lines))
        native = native_score(folder, hyp, cfg, scorer)
        ds = scorer.KaldiDiarizationDataset(data_dir=str(folder), chunk_size=data["chunk_size"], context_size=data["context_recp"],
            input_transform=data["feat_type"], frame_size=data["feat"]["win_length"], frame_shift=data["feat"]["hop_length"],
            subsampling=data["subsampling"], rate=data["feat"]["sample_rate"], label_delay=data["label_delay"],
            n_speakers=data["num_speakers"], use_last_samples=data["use_last_samples"], shuffle=data["shuffle"])
        evidence = {}
        totals = {k:Counter() for k in ["blind","oracle_sad","overlap_stats"]}
        for i in range(len(ds)):
            gold, sid = ds.__getfulllabel__(i)
            with h5py.File(hyp/f"{sid}.h5") as f:
                outcome = score_condition(gold.numpy().astype(bool), f["T_hat"][:])
            for key, stats in outcome.items():
                totals[key].update(stats)
            evidence[sid] = outcome
        if set(evidence) != set(sessions) or native["recordings"] != len(sessions):
            raise ValueError("Incomplete score")
        for k in ["blind","oracle_sad"]:
            v = totals[k]
            totals[k] = dict(v, DER=sum(v[n] for n in ["miss","fa","confusion"])/v["reference"])
        scores[convention] = dict(native=native, independently_counted=totals, per_recording=evidence)
    report = dict(split=a.split, seed=23, order=sessions, input_manifest_sha256=digest(a.receipt), model_sha256=digest(checkpoint),
        config_sha256=digest(cfgfile), author_scorer_sha256=digest(scorer_path), code_sha256=digest(__file__),
        targets={"dev":dict(blind=20.97,oracle_sad=16.74,overlap=14.1),"test":dict(blind=20.76,oracle_sad=16.66,overlap=14.6)}[a.split],
        recordings=rows, scores=scores, scope="Blind uses model audio only. Oracle-SAD applies Algorithm 1 of Horiguchi et al. after inference on the 10 ms scoring grid; speaker identity and active-speaker cardinality are withheld. Both released reference conventions are reported.")
    (a.output/"scores.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__ == "__main__":
    main()
