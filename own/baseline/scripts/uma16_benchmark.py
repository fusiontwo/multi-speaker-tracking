"""Run the sixteen registered research tasks on one original UMA-16 recording."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import soundfile as sf
from evaluation.io import digest, read_rttm_recording
from evaluation.rebuild.uma16 import channels, score, score_transcript
from scripts.reproduce_suite import ROOT


def waveform(capture, registration, inputs, sid, selected, rate, subtype=None):
    """Cache one declared physical channel selection; each waveform keeps the session ID."""
    group = inputs / ("ch" + "-".join(map(str, selected)))
    group.mkdir(exist_ok=True)
    raw = group / (sid + ".wav")
    if not raw.exists():
        channels(capture, registration, raw, selected)
    info = sf.info(raw)
    if info.samplerate == rate and (subtype is None or info.subtype == subtype):
        return raw
    target = group / (str(rate) + (subtype or ""))
    target.mkdir(exist_ok=True)
    wave = target / (sid + ".wav")
    if not wave.exists():
        # The full multichannel filter is identical for all selected channels.
        with tempfile.TemporaryDirectory(dir=target) as tmp:
            stage = Path(tmp) / wave.name
            subprocess.run(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-nostdin",
                    "-i",
                    str(raw),
                    "-map",
                    "0:a:0",
                    "-ar",
                    str(rate),
                    "-c:a",
                    "pcm_s16le" if subtype == "PCM_16" else "pcm_s32le",
                    str(stage),
                ],
                check=True,
            )
            stage.rename(wave)
    return wave


def prior_artifacts(workspace, sid):
    return dict(
        diarizen_json=str(workspace / "diarizen" / "pred" / (sid + ".json")),
        diarizen_rttm=str(workspace / "diarizen" / "pred" / (sid + ".rttm")),
        community_rttm=str(
            workspace / "pyannote_community1" / "pred" / (sid + ".rttm")
        ),
        nemo_rttm=str(
            workspace / "nemotron3_diarization" / "pred/rttm" / (sid + ".rttm")
        ),
    )


def validate_inputs(capture, registration, auxiliary):
    ref = json.loads(registration.read_text())
    if not auxiliary and ref.get("cohort") != "co_present_natural_conversation":
        raise ValueError(
            "Track B requires a registered co-present natural conversation"
        )
    if auxiliary and ref.get("cohort") == "co_present_natural_conversation":
        raise ValueError("Use the natural conversation cohort for this registration")
    info = sf.info(capture)
    if info.channels != 16 or digest(capture) != ref["source_sha256"]:
        raise ValueError("Capture differs from the registered 16-channel recording")
    if (
        len(set(ref["speakers"])) not in (8, 9, 10)
        or abs(info.duration - ref["duration"]) > 1 / info.samplerate
    ):
        raise ValueError("Participant count or duration differs from the registration")
    sid = ref["session"]
    if not sid or Path(sid).name != sid or sid in (".", ".."):
        raise ValueError("Expected a single session identifier")
    return ref


def nemo_metadata(work, wave, ref):
    sid = ref["session"]
    truth = work / "scoring.rttm"
    truth.write_text(
        "".join(
            f"SPEAKER {sid} 1 {t['start']:.6f} {t['end'] - t['start']:.6f} <NA> <NA> {t['speaker']} <NA> <NA>\n"
            for t in ref["reference"]
        )
    )
    uem = work / "scoring.uem"
    uem.write_text("".join(f"{sid} 1 {a:.6f} {b:.6f}\n" for a, b in ref["uem"]))
    path = work / "nemo.jsonl"
    path.write_text(
        json.dumps(
            dict(
                audio_filepath=str(wave),
                offset=0,
                duration=ref["duration"],
                text="-",
                label="infer",
                rttm_filepath=str(truth),
                uem_filepath=str(uem),
            )
        )
        + "\n"
    )
    return str(path)


def run_model(
    name, spec, config, ref, capture, registration, workspace, inputs, completed
):
    dependencies = spec["dependencies"]
    missing = [
        d for d in dependencies if completed.get(d, {}).get("status") != "measured"
    ]
    if missing:
        return dict(status="missing_dependency", dependencies=missing)
    if config is None:
        return dict(status="unconfigured", requirements=spec["requires"])
    missing = [k for k in spec["requires"] if k not in config]
    if missing:
        return dict(status="missing_input", requirements=missing)
    if not spec["recipe"]:
        return dict(status="missing_adapter", reason=spec["scope"])
    if config.get("target_provenance") not in (
        None,
        "estimated",
        "oracle",
        "externally_enrolled",
    ):
        raise ValueError("Declare target direction provenance")
    sid = ref["session"]
    work = workspace / name
    work.mkdir()
    n = spec["input_channels"]
    selected = config.get("channels", [0] if n == 1 else [])
    if (
        len(selected) != n
        or len(set(selected)) != n
        or any(type(i) != int or i not in range(16) for i in selected)
        or (n == 1 and selected != [0])
    ):
        raise ValueError(
            f"{name} requires {n} distinct predeclared physical channels, ch0 for mono"
        )
    params = prior_artifacts(workspace, sid)
    params.update(work=str(work), session=sid, duration=ref["duration"])
    wave = None
    if n:
        wave = waveform(
            capture,
            registration,
            inputs,
            sid,
            selected,
            spec["rate_hz"],
            spec.get("subtype"),
        )
        observed = work / "observation.jsonl"
        rec = dict(
            recording="array",
            audio_paths=[str(wave)],
            channels=n,
            sample_rate=spec["rate_hz"],
            duration=sf.info(wave).duration,
        )
        observed.write_text(
            json.dumps(
                dict(dataset="uma16", split="test", session=sid, recordings=[rec])
            )
            + "\n"
        )
        params.update(wave=str(wave), observation=str(observed))
        if name == "nemotron3_diarization":
            params["nemo_manifest"] = nemo_metadata(work, wave, ref)
    if config.keys() & params.keys():
        raise ValueError(
            "Capture, observations, upstream estimates and outputs are assigned by the suite"
        )
    bindings = work / "bindings.json"
    bindings.write_text(json.dumps({**config, **params}, indent=2))
    receipt = work / "process.json"
    with (work / "execution.log").open("x") as log:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "scripts.reproduce_suite",
                spec["recipe"],
                "--bindings",
                str(bindings),
                "--receipt",
                str(receipt),
            ],
            cwd=ROOT,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
        )
    product = work / spec["product"].format(session=sid)
    data = {}
    if product.suffix == ".json":
        data = json.loads(product.read_text())
    elif product.suffix == ".jsonl":
        lines = product.read_text().splitlines()
        if len(lines) != 1:
            raise ValueError("Expected a single recording")
        data = json.loads(lines[0])
    elif product.suffix == ".rttm":
        data = dict(segments=read_rttm_recording(product, sid))
    if wave:
        wave_hash = digest(wave)
        if any(
            data.get(k) and data[k] != wave_hash
            for k in ("audio_sha256", "input_sha256", "source_sha256")
        ):
            raise ValueError("Model output differs from the supplied waveform")
    if data.get("session", sid) != sid:
        raise ValueError("Model output has a different session")
    scores = {}
    if "activity" in spec["metrics"]:
        scores["activity"] = score(ref, data["segments"])
    if "words" in spec["metrics"]:
        scores["words"] = score_transcript(ref, data)
    if name == "mca_dcf_ds":
        scores["activity"] = score(
            ref, json.loads((product.parent / "activity.json").read_text())
        )
    process = json.loads(receipt.read_text())
    compute = next(
        (
            data[k]
            for k in (
                "inference_seconds",
                "runtime_seconds",
                "elapsed_s_including_frontend",
                "seconds",
            )
            if isinstance(data.get(k), (float, int))
        ),
        None,
    )
    return dict(
        status="measured",
        scope=spec["scope"],
        task=spec["task"],
        channels=selected,
        input_rate=spec["rate_hz"] if n else None,
        source_sha256=ref["source_sha256"],
        model_input_sha256=digest(wave) if wave else None,
        upstream_products={d: completed[d]["product_sha256"] for d in dependencies},
        product_sha256=digest(product),
        process_receipt_sha256=digest(receipt),
        measurements=scores,
        waveform_subtype=sf.info(wave).subtype if wave else None,
        wall_including_load_seconds=process["elapsed_with_load_seconds"],
        wall_RTF_including_load=process["elapsed_with_load_seconds"] / ref["duration"],
        compute_seconds=compute,
        compute_RTF=compute / ref["duration"] if compute is not None else None,
        peak_rss_kib=process["child_peak_rss_kib"],
        device_samples=process["device_samples_util_pct_and_used_MiB"],
        conditioning={
            k: config[k]
            for k in ("sources", "count_source", "azimuth", "target_provenance")
            if k in config
        },
        sidecar_sha256={
            k: digest(config[k])
            for k in ("conditioning", "geometry", "acceptance")
            if k in config
        },
        capacity_notes=spec["scope"],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("capture", "registration", "bindings", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--auxiliary-replay", action="store_true")
    a = parser.parse_args()
    capture, registration = a.capture.resolve(), a.registration.resolve()
    ref = validate_inputs(capture, registration, a.auxiliary_replay)
    specs = json.loads((ROOT / "configs/uma16_tasks.json").read_text())
    config = json.loads(a.bindings.read_text())
    if config.keys() - specs.keys():
        raise ValueError("Unknown model in bindings")
    out = a.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    inputs = out / "waveforms"
    inputs.mkdir()
    rows = {}
    report = dict(
        cohort="loudspeaker_replay"
        if a.auxiliary_replay
        else "co_present_natural_conversation",
        capture_sha256=ref["source_sha256"],
        registration_sha256=digest(registration),
        bindings_sha256=digest(a.bindings),
        rttm_sha256=ref["rttm_sha256"],
        transcript_sha256=ref["transcript_sha256"],
        duration=ref["duration"],
        models=rows,
    )
    for name, spec in specs.items():
        try:
            rows[name] = run_model(
                name,
                spec,
                config.get(name),
                ref,
                capture,
                registration,
                out,
                inputs,
                rows,
            )
        except (OSError, ValueError, KeyError, subprocess.SubprocessError) as e:
            rows[name] = dict(status="failed", error=str(e))
        partial = out / "results.partial"
        partial.write_text(json.dumps(report, indent=2) + "\n")
        partial.replace(out / "results.json")
    if any(r["status"] == "failed" for r in rows.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
