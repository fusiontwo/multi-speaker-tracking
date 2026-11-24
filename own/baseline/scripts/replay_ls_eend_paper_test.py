"""Replay the released real-data test frontend and its exclusion of the termination attractor."""

import argparse
import io
from pathlib import Path
import json
import shutil

import h5py
import numpy as np
from scipy.signal import resample_poly
import soundfile as sf
import torch

from baselines.ls_eend.run import UPSTREAM
from common.file_hash import sha256_file as digest
from scripts.replay_ls_eend_native import PAPER_RELEASE, native_components, native_score


def write_prediction(path, posterior):
    temp = path.with_suffix(".partial")
    with h5py.File(temp, "w") as stream:
        stream.create_dataset("T_hat", data=posterior)
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=["dev", "test"])
    parser.add_argument("previous_work", type=Path)
    parser.add_argument("previous_score", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--paper-repo", type=Path, help="Original August 2025 LS-EEND repository in torch 1.13.0.")
    parser.add_argument("--compare-run", type=Path, help="Verified recent-release score on the same split and PCM.")
    parser.add_argument("--compare-hyp", type=Path, help="Recent-release paper_features folder named by that score.")
    args = parser.parse_args()
    if bool(args.compare_run) != bool(args.compare_hyp):
        parser.error("--compare-run and --compare-hyp must be supplied together")
    _, scorer, scorer_src, cfg_src, cfg, d, ckpt, model = native_components(23, args.paper_repo)
    from datasets.diarization_dataset_on_the_fly import KaldiDiarizationDataset
    original = json.loads(args.previous_score.read_text())
    roster = original["recordings"]
    compare = json.loads(args.compare_run.read_text()) if args.compare_run else None
    if compare and (compare["split"] != args.split or compare["model_sha256"] != digest(ckpt)
                    or set(compare["recordings"]) != set(roster)):
        raise ValueError("Comparison model, split or roster differs")
    if (len(roster) != {"dev": 18, "test": 16}[args.split] or original["split"] != args.split
            or d["label_delay"] != 0 or d["max_speakers"] != 4 or d["shuffle"]):
        raise ValueError("Different AMI split or native test config")
    paths = [args.work / name for name in ("audio_only", "fixed_slots", "paper_features")]
    for path in paths:
        path.mkdir(parents=True, exist_ok=True)
    blind, fixed, fresh = paths
    for name in ("wav.scp", "reco2dur"):
        shutil.copyfile(args.previous_work / "only_words" / name, blind / name)
    # The original Kaldi loader requires this file even to extract unlabelled features.
    (blind / "utt2spk").touch(exist_ok=True)
    if (blind / "utt2spk").stat().st_size or {f.name for f in blind.iterdir()} != {"wav.scp", "reco2dur", "utt2spk"}:
        raise ValueError("The inference input directory must contain only audio and durations")
    ds = KaldiDiarizationDataset(str(blind), data_type="val", chunk_size=d["val_chunk_size"],
        chunk_step=d["val_chunk_step"], context_size=d["context_recp"], input_transform=d["feat_type"],
        frame_size=d["feat"]["win_length"], frame_shift=d["feat"]["hop_length"], subsampling=d["subsampling"],
        rate=d["feat"]["sample_rate"], label_delay=d["label_delay"], n_speakers=d["num_speakers"],
        use_last_samples=d["use_last_samples"], shuffle=False)
    ds.data.segments = {sid: [] for sid in roster}
    ds.data.utt2spk = {}
    if len(ds) != len(roster) or set(ds.data.wavs) != set(roster):
        raise ValueError("Roster differs or more than one window in a recording")
    sources = (Path("data_external/ami_ihm_development/audio") if args.split == "dev"
               else Path(".runtime/audit16_ami_mhm_mirror"))
    rows = {}
    for i in range(len(ds)):
        sid = ds.chunk_indices[i][0]
        src = sources / (sid+".flac")
        if digest(src) != roster[sid]["input_sha256"]:
            raise ValueError(f"Different source for {sid}")
        wav = Path(ds.data.wavs[sid])
        if compare:
            registered = compare["recordings"][sid]
            if registered["audio_sha256"] != digest(src) or registered["downsampled_sha256"] != digest(wav):
                raise ValueError(f"Comparison requires identical original and downsampled PCM for {sid}")
        else:
            raw, sr = sf.read(src, dtype="float32")
            pcm, sr8 = sf.read(wav, dtype="int16")
            transport = io.BytesIO()
            sf.write(transport, resample_poly(raw, 1, 2), 8000, format="WAV", subtype="PCM_16")
            transport.seek(0)
            expected, _ = sf.read(transport, dtype="int16")
            if sr != 16000 or sr8 != 8000 or not np.array_equal(expected, pcm):
                raise ValueError(f"8 kHz PCM differs from the verified source for {sid}")
        feat, empty_target, returned = ds[(i, 23)]
        if empty_target.shape[1] or sid != returned:
            raise ValueError("Expected audio-only native validation features")
        with torch.inference_mode():
            logits = model.test([feat], [len(feat)], max_nspks=d["max_speakers"]+2)[0][0]
            if args.paper_repo is None:
                posterior = logits[:, 1:-1].sigmoid().numpy()
            else:
                posterior = 1 / (1 + np.exp(-logits[:, 1:-1].numpy()))
        old = args.previous_work / "hyp" / (sid+".h5")
        if digest(old) != roster[sid]["posterior_sha256"]:
            raise ValueError("Original streaming-helper outputs changed")
        with h5py.File(old) as h:
            all_slots = h["T_hat"][:]
        if all_slots.shape[1] != 5 or posterior.shape[1] != 4:
            raise ValueError("Expected four speaker channels and one termination channel")
        write_prediction(fixed / old.name, all_slots[:, :-1])
        write_prediction(fresh / old.name, posterior)
        frames = min(len(posterior), len(all_slots))
        rows[sid] = dict(audio_sha256=digest(src), downsampled_sha256=digest(wav),
            original_frames=len(all_slots), paper_frames=len(posterior), original_sha256=digest(old),
            active_termination_frames=int(np.count_nonzero(all_slots[:, -1] > .5)),
            changed_shared_speaker_decisions=int(np.count_nonzero((all_slots[:frames, :-1] > .5) != (posterior[:frames] > .5))),
            paper_posterior_sha256=digest(fresh / old.name))
        if compare:
            other_file = args.compare_hyp / old.name
            if digest(other_file) != registered["paper_posterior_sha256"]:
                raise ValueError(f"Changed comparison posterior for {sid}")
            with h5py.File(other_file) as stream:
                other = stream["T_hat"][:]
            if other.shape != posterior.shape or not np.isfinite(posterior).all():
                raise ValueError(f"Invalid posterior for {sid}")
            rows[sid].update(compared_posterior_sha256=digest(other_file),
                posterior_max_abs_delta=float(np.max(np.abs(other-posterior))),
                decisions_changed_across_releases=int(np.count_nonzero((other>.5) != (posterior>.5))))
        print(sid, rows[sid], flush=True)
    if set(rows) != set(roster):
        raise ValueError("Missing native inference")
    refs = args.previous_work / "only_words"
    scores = {name: native_score(refs, folder, cfg, scorer) for name, folder in
              [("streaming_helper", args.previous_work/"hyp"), ("fixed_slots", fixed), ("paper_test", fresh)]}
    if any(s["recordings"] != len(roster) for s in scores.values()):
        raise ValueError("Incomplete native DER")
    source = UPSTREAM if args.paper_repo is None else args.paper_repo/"LS-EEND"
    release_sources = ["train_dia_fintun_real.py", "train/oln_tfm_enc_dec_spk_pit_on_the_fly.py",
                       "datasets/diarization_dataset_on_the_fly.py", "datasets/feature.py", "visualize/gen_h5_output.py",
                       *[str(f.relative_to(source)) for f in sorted((source/"nnet").rglob("*.py"))]]
    if args.paper_repo is None:
        release_sources.append("streaming_infer_dia.py")
    result = dict(split=args.split, model_sha256=digest(ckpt), config_sha256=digest(cfg_src),
        torch_version=torch.__version__, numpy_version=np.__version__, paper_revision=PAPER_RELEASE if args.paper_repo else None,
        code={p:digest(source/p) for p in release_sources}, scorer_sha256=digest(scorer_src),
        previous_score_sha256=digest(args.previous_score), recordings=rows, scores=scores,
        conditioning="Audio and duration only. Four fixed speaker channels, zero label delay, no median filter, threshold 0.5. Reference used for scoring only.")
    if compare:
        result.update(compared_run_sha256=digest(args.compare_run),
                      decisions_changed_across_releases=sum(r["decisions_changed_across_releases"] for r in rows.values()),
                      largest_posterior_delta=max(r["posterior_max_abs_delta"] for r in rows.values()),
                      recent_release_DER=compare["scores"]["paper_test"]["DER"])
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
