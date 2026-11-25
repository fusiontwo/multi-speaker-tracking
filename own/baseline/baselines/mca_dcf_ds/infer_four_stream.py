"""Real-array four-stream MC inference using the estimated native SC enrollments and trained NSD."""

import argparse
import importlib
import json
from pathlib import Path
import subprocess
import tempfile
from time import perf_counter

import kaldiio
import numpy as np
from scipy.io import wavfile
import torch
from baselines.mca_dcf_ds.upstream import load_predecessor_nsd, MCSeparator
from experiments import notsofar_precursor as precursor
from experiments.notsofar_adapted_separation import separate
from evaluation.io import digest, load_audio, read_jsonl, write_jsonl
from scripts.serial_experiments import save


def require_acceptance(receipt, weight):
    result = json.loads(receipt.read_text())
    protocol = receipt.parent / "protocol.json"
    if (
        digest(protocol) != result["protocol"]
        or digest(receipt.parent / "sources.csv") != result["table"]
    ):
        raise ValueError("Controlled separation measurements changed")
    plan = json.loads(protocol.read_text())
    if (
        plan.get("decoder") != "identity_stitched"
        or plan.get("decoder_code") != digest("baselines/mca_dcf_ds/continuous_mc.py")
        or digest("configs/mca_separation_acceptance.json") != plan["config_sha256"]
        or list(plan["weights"].values()) != [digest(weight)]
        or set(result["conditions"]) != {"1", "2", "4"}
        or not result["passed"]
        or not all(v["passed"] for v in result["conditions"].values())
    ):
        raise ValueError(
            "Selected checkpoint has not passed fixed-identity single, two- and four-speaker separation"
        )


def adapted_activity(directory, precursor_dir, session, device, channels):
    training = precursor.read(directory / "complete.json")
    synthesis = directory.parent / "synthesis/complete.json"
    front = precursor.read(precursor_dir / "complete.json")
    if (
        (
            training["session"],
            training["device"],
            training["epochs"],
            training["status"],
        )
        != (session, device, 5, "scored_five_epochs")
        or digest(synthesis) != training["inputs"]["synthesis"]
        or precursor.read(synthesis)["inputs"]["channels"] != channels
        or digest(precursor_dir / "complete.json") != training["inputs"]["parent"]
        or front["source_sha256"] != channels[0]
        or digest(precursor_dir / "frontend_metadata.json")
        != front["files"]["frontend_metadata.json"]
    ):
        raise ValueError("Adaptation belongs to another meeting, array or precursor")
    for name in ("posterior.npz", "profiles.json", "training_protocol.json"):
        if digest(directory / name) != training["files"][name]:
            raise ValueError(f"Changed adapted artifact {name}")
    speakers = precursor.read(precursor_dir / "frontend_metadata.json")["speakers"]
    segments = precursor.read(directory / "profiles.json")["after"]
    with np.load(directory / "posterior.npz") as data:
        probabilities = data["probabilities"]
    if (
        probabilities.ndim != 2
        or len(speakers) != probabilities.shape[0]
        or not np.isfinite(probabilities).all()
    ):
        raise ValueError("Changed adapted slot roster or posterior")
    if not {r["speaker"] for r in segments} <= set(speakers):
        raise ValueError("Unknown identity in adapted activity")
    return {"probabilities": probabilities}, segments, speakers


def retained_student(directory):
    """Resolve only a device checkpoint certified by its five-epoch training run."""
    receipt = precursor.read(directory / "complete.json")
    expected = receipt["files"].get("model.pt")
    if receipt.get("epochs") != 5 or not expected:
        raise ValueError(f"The five-epoch adaptation at {directory} must retain model.pt for other microphones. "
                         "Rebuild it with experiments.notsofar_device_kd --replay-device in a separate output directory.")
    student = directory / "model.pt"
    if not student.is_file() or digest(student) != expected:
        raise ValueError(f"Missing or different adapted student checkpoint: {student}")
    return student, expected


def fuse_adapted_channels(args, rec, cached, channel_zero, speakers, output, student_asset):
    from baselines.mca_dcf_ds.channel_fusion import fuse
    from baselines.mca_dcf_ds.session_nsd import binary_segments

    student, student_sha256 = student_asset
    trained = precursor.read(args.adapted_device / "complete.json")
    prior = cached / "sc_prior.json"
    if precursor.read(cached / "complete.json")["files"]["sc_prior.json"] != digest(prior):
        raise ValueError("Changed device enrollment prior")
    paths = rec["audio_paths"]
    if len(paths) != 7 or len({Path(p).resolve() for p in paths}) != 7:
        raise ValueError("Seven original microphone files required")
    with np.load(args.adapted_device / "posterior.npz") as z:
        timing = {k:z[k] for k in ("coverage","slots","starts")}
    boundaries = np.arange(channel_zero.shape[1]+1)*.01
    probabilities = [dict(channel=0, speakers=speakers, activity=channel_zero,
                          boundaries_seconds=boundaries, speaker_coverage=timing["coverage"])]
    model, _ = load_predecessor_nsd(student)
    with kaldiio.ReadHelper("ark:" + precursor.BANK) as reader:
        bank = np.stack([v for _,v in reader]).reshape(-1,100)
    lineage = [dict(channel=0, native_posterior_sha256=trained["files"]["posterior.npz"])]
    for channel in range(1,7):
        with tempfile.TemporaryDirectory(dir=output) as tmp:
            front = Path(tmp) / "kaldi"
            subprocess.run([args.frontend_python,"-m","baselines.mca_dcf_ds.kaldi_features","--manifest",str(args.manifest),
                            "--dataset",args.dataset,"--session",args.session,"--recording",args.recording,
                            "--prior",str(prior),"--channel",str(channel),"--output",str(front),"--fbank-frame-shift-ms","10"],check=True)
            meta = precursor.read(front/"metadata.json")
            if (meta["speakers"] != speakers or meta["conditioning"] != "estimated" or meta["channel"] != channel
                    or meta["prior_sha256"] != digest(prior) or Path(meta["audio_path"]).resolve() != Path(paths[channel]).resolve()):
                raise ValueError("Different physical microphone, estimated prior or enrollment identities")
            arr, _, _, _ = precursor.infer(front, model.eval(), bank)
            if any(not np.array_equal(arr[key], value) for key,value in timing.items()):
                raise ValueError("Channel NSD clock or identity support differs")
            probabilities.append(dict(channel=channel,speakers=speakers,activity=arr["probabilities"],
                                      boundaries_seconds=boundaries,speaker_coverage=arr["coverage"]))
            lineage.append(dict(channel=channel, frontend_metadata_sha256=digest(front/"metadata.json"),
                                features_sha256=digest(front/"features.npz")))
    mean = fuse(probabilities)
    np.savez_compressed(output/"fused_student.npz", probabilities=np.stack([r["activity"] for r in probabilities]),
                        fused=mean, speakers=np.asarray(speakers), **timing)
    save(output/"fused_student.json", dict(student_sha256=student_sha256, adaptation_sha256=digest(args.adapted_device/"complete.json"),
         inputs=[digest(p) for p in paths], channels=lineage, prior_sha256=digest(prior), arrays_sha256=digest(output/"fused_student.npz")))
    return {"probabilities":mean}, binary_segments(mean>.5,speakers,boundaries)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir", required=True, type=Path)
    p.add_argument("--session", required=True)
    p.add_argument(
        "--dataset", choices=["notsofar", "libricss", "uma16"], default="notsofar"
    )
    p.add_argument("--manifest", type=Path, default=precursor.MANIFEST)
    p.add_argument("--frontend-python", default=".venv/bin/python")
    p.add_argument("--recording", default="mc_plaza_0")
    p.add_argument("--output", required=True, type=Path)
    p.add_argument(
        "--acceptance",
        type=Path,
        help="Measured controlled separation result for the selected weights",
    )
    p.add_argument(
        "--adapted-device",
        type=Path,
        help="Optional verified five-epoch local target-device KD directory",
    )
    p.add_argument("--rtm-teacher", type=Path,
                   help="Replace separator time probabilities with a separately trained local NSD; keep the diarization output.")
    p.add_argument("--fuse-adapted-channels", action="store_true",
                   help="Average seven aligned adapted-student NSD probabilities for diarization and separation.")
    p.add_argument(
        "--diagnostic",
        action="store_true",
        help="Allow an unqualified branch for trace inspection",
    )
    a = p.parse_args(argv)
    if a.fuse_adapted_channels and (not a.adapted_device or a.rtm_teacher):
        p.error("Seven-channel student fusion requires an adapted device and uses its own separation time masks")
    student_asset = retained_student(a.adapted_device) if a.fuse_adapted_channels else None
    out = a.output
    summary = precursor.read(a.model_dir / "summary.json")
    path = a.model_dir / "selected.pt"
    if digest(path) != summary["checkpoint_sha256"]:
        raise ValueError("Invalid selected checkpoint")
    if not a.diagnostic:
        if not a.acceptance:
            p.error(
                "A controlled speaker-separation receipt is required for a qualified run"
            )
        require_acceptance(a.acceptance, path)
    if (out / "complete.json").is_file():
        raise FileExistsError("Preserve completed native inference")
    out.mkdir(parents=True, exist_ok=True)
    saved = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if saved["slots"] != 4 or saved["protocol_sha256"] != digest(
        a.model_dir / "protocol.json"
    ):
        raise ValueError("Wrong model")
    s = next(
        z
        for z in read_jsonl(a.manifest)
        if z["session"] == a.session and z["dataset"] == a.dataset
    )
    rec = next(r for r in s["recordings"] if r["recording"] == a.recording)
    if rec["channels"] != 7 or rec["sample_rate"] != 16000:
        raise ValueError("Seven synchronized 16 kHz channels required")
    cached = precursor.OUT / s["split"] / s["session"] / a.recording
    protocol = dict(
        model=summary["checkpoint_sha256"],
        inputs=[digest(f) for f in rec["audio_paths"]],
        session=s["session"],
        recording=a.recording,
        window_samples=204800,
        hop_samples=102400,
        local_slots=4,
        device="cuda",
        seed=2026,
        stft_frame=1024,
        stft_step=256,
        code=digest(__file__),
        prior="Estimated x-vector spectral clustering computed on raw ch0, SC frontend reused if its waveform matches.",
    )
    if a.adapted_device:
        if a.dataset != "notsofar":
            p.error("Cached adaptation requires its original NOTSOFAR device")
        protocol.update(
            prior="Released SC NSD parent adapted for five epochs with the local teacher on estimated target-device mixtures",
            adapted_receipt_sha256=digest(a.adapted_device / "complete.json"),
            adapted_posterior_sha256=digest(a.adapted_device / "posterior.npz"),
        )
    if a.rtm_teacher:
        from baselines.mca_dcf_ds.train_adaptation import checkpoint_contract

        weight = a.rtm_teacher / "selected.pt"
        manifest = a.rtm_teacher / "teacher_manifest.json"
        trained = precursor.read(a.rtm_teacher / "completion.json")
        lineage = checkpoint_contract(precursor.PARENT, weight, manifest, {"source_recording": a.session})
        training_protocol = precursor.read(a.rtm_teacher / "protocol.json")
        test_ids = {r["session"] for r in read_jsonl(a.manifest) if r["dataset"] == a.dataset and r["split"] == "test"}
        if (not trained["independently_optimized"] or digest(manifest) != trained["teacher_manifest_sha256"]
                or digest(lineage["training_data_source"]) != training_protocol["corpus_sha256"]
                or test_ids.intersection(lineage["training_recording_ids"])):
            raise ValueError("Unverified or overlapping RTM training data")
        protocol["rtm"] = dict(checkpoint_sha256=lineage["checkpoint_sha256"], manifest_sha256=digest(manifest),
                               role="local independently trained NSD, separator input only", frame_shift_ms=10)
    if a.fuse_adapted_channels:
        protocol["channel_fusion"] = dict(channels=list(range(7)), representation="adapted NSD probabilities",
                                          reduction="aligned arithmetic mean", checkpoint_sha256=student_asset[1])
    pp = out / "protocol.json"
    if pp.exists() and precursor.read(pp) != protocol:
        raise ValueError("Invalid previous run")
    save(pp, protocol)
    torch.set_num_threads(2)
    torch.manual_seed(2026)
    torch.cuda.manual_seed_all(2026)
    start = perf_counter()
    audio, sr = load_audio(rec)
    if a.adapted_device:
        arr, seg, speakers = adapted_activity(
            a.adapted_device, cached, a.session, a.recording, protocol["inputs"]
        )
        sc_s = precursor.read(cached / "sc_metadata.json")["seconds"]
        if a.fuse_adapted_channels:
            arr, seg = fuse_adapted_channels(a, rec, cached, arr["probabilities"], speakers, out, student_asset)
    if not a.adapted_device or a.rtm_teacher:
        with tempfile.TemporaryDirectory(dir=out) as temp:
            work = Path(temp)
            front = work / "frontend"
            if a.dataset != "uma16" and (cached / "complete.json").exists():
                item = precursor.read(cached / "complete.json")
                prior = cached / "sc_prior.json"
                if item["source_sha256"] != protocol["inputs"][0] or item["files"][
                    "sc_prior.json"
                ] != digest(prior):
                    raise ValueError("Incompatible spectral clustering prior")
                sc_s = precursor.read(cached / "sc_metadata.json")["seconds"]
            else:
                plan = work / "audio.json"
                save(
                    plan,
                    [
                        dict(
                            dataset=a.dataset,
                            session=a.session,
                            recording=a.recording,
                            audio_path=rec["audio_paths"][0],
                            channel=0,
                            sample_rate=sr,
                            duration=rec["duration"],
                        )
                    ],
                )
                stage = perf_counter()
                subprocess.run(
                    [
                        a.frontend_python,
                        "-m",
                        "baselines.mca_dcf_ds.initial_clustering",
                        "--input",
                        str(plan),
                        "--output",
                        str(work / "sc"),
                    ],
                    check=True,
                )
                sc_s = perf_counter() - stage
                prior = work / "sc/000/prior.json"
            subprocess.run(
                [
                    a.frontend_python,
                    "-m",
                    "baselines.mca_dcf_ds.kaldi_features",
                    "--manifest",
                    str(a.manifest),
                    "--dataset",
                    a.dataset,
                    "--session",
                    a.session,
                    "--recording",
                    a.recording,
                    "--prior",
                    str(prior),
                    "--output",
                    str(front),
                    "--fbank-frame-shift-ms",
                    "10",
                ],
                check=True,
            )
            with kaldiio.ReadHelper("ark:" + precursor.BANK) as reader:
                bank = np.stack([v for _, v in reader]).reshape(-1, 100)
            frontend_speakers = precursor.read(front / "metadata.json")["speakers"]
            if not a.adapted_device:
                nsd, _ = load_predecessor_nsd(precursor.PARENT)
                nsd.load_state_dict(saved["nsd"], strict=True)
                arr, seg, _, _ = precursor.infer(front, nsd.eval(), bank)
                speakers = frontend_speakers
                del nsd
            if a.rtm_teacher:
                nsd, _ = load_predecessor_nsd(weight)
                replacement, _, _, _ = precursor.infer(front, nsd.eval(), bank)
                del nsd
                masks = replacement["probabilities"]
                if (speakers != frontend_speakers or masks.shape != arr["probabilities"].shape
                        or not np.isfinite(masks).all() or np.any((masks < 0) | (masks > 1))):
                    raise ValueError("RTM identity, frame grid or probability range differs")
                np.savez_compressed(out / "rtm.npz", diarization=arr["probabilities"], separator=masks,
                                    speakers=np.asarray(speakers))
    network_cls, decoder = MCSeparator, separate
    if saved.get("feature_profile") == "sc_magnitude_mvn":
        from baselines.mca_dcf_ds.repair_spatial_transfer import TransferredMC
        from baselines.mca_dcf_ds.continuous_mc import separate as decoder

        network_cls = TransferredMC
    mc = network_cls(channels=7, speakers=4, conformer_config=saved["conformer"])
    mc.load_state_dict(saved["mc"], strict=True)
    mc.cuda().eval()
    feature = importlib.import_module(
        "css_conformer_noise_jointrain_800_sc.css_with_conformer.executor.feature"
    )
    stft = feature.STFT(1024, 256, window="hann", normalize=True).cuda()
    torch.cuda.reset_peak_memory_stats()
    tick = perf_counter()
    waves, windows, error = decoder(audio, masks if a.rtm_teacher else arr["probabilities"], mc, stft, protocol)
    if not a.diagnostic and any(
        np.array_equal(waves[i], waves[j]) and np.any(waves[i])
        for i in range(len(waves))
        for j in range(i)
    ):
        raise ValueError(
            "Different enrolled speakers produced an identical non-silent waveform"
        )
    sep_s = perf_counter() - tick
    files = []
    for i, y in enumerate(waves):
        f = out / f"slot_{i}.wav"
        # libsndfile adds a wall-clock timestamp to the optional float WAV PEAK chunk.
        wavfile.write(f, sr, np.asarray(y, dtype=np.float32))
        files.append(
            dict(speaker=speakers[i], file=str(f), sha256=digest(f), samples=len(y))
        )
    write_jsonl(out / "windows.jsonl", windows)
    save(out / "activity.json", seg)
    save(
        out / "complete.json",
        dict(
            protocol_sha256=digest(pp),
            segments_sha256=digest(out / "activity.json"),
            streams=files,
            elapsed_s_including_frontend=perf_counter() - start,
            SC_cost_s=sc_s,
            separator_s=sep_s,
            peak_separator_bytes=torch.cuda.max_memory_allocated(),
            max_raw_roundtrip_error=error,
            acceptance_sha256=digest(a.acceptance) if a.acceptance else None,
            diagnostic=a.diagnostic,
            **({"rtm_probabilities_sha256": digest(out / "rtm.npz")} if a.rtm_teacher else {}),
            **({"fused_student_sha256": digest(out / "fused_student.json")} if a.fuse_adapted_channels else {}),
            scope=(
                "Local four-stream separator with five-epoch device-specific KD activity, no reference conditioning."
                if a.adapted_device
                else "Unadapted trained MC-DCF-DS branch, estimated SC enrollment, joint NSD, masks, MVDR and stitched outputs. No reference activity, counts or target boundaries supplied."
            ),
        ),
    )


if __name__ == "__main__":
    main()
