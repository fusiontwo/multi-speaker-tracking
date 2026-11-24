"""Disentangle separator weights, steering and ASR in one registered LibriReplay dialogue."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

from common.file_hash import sha256_file as sha

PILOT = Path("results/metrics/patse_replay_geometric/first_dialogue")
SELECTED = Path("results/audit_16/patse_recorded")
EMPIRICAL = Path("results/metrics/patse_replay_transfer")
SELECTION = Path("results/metrics/four_model_validation/patse/selected.json")
PILOT_WEIGHT = Path("results/metrics/patse_paired_room_supervision/best.pt")
CLEAN = Path("results/metrics/patse_original_asr/clean_sources.jsonl")
WHISPER = Path(".runtime/audit16_whisper")
ASR_CONFIG = Path("configs/patse_asr.json")


def read(path):
    return json.loads(path.read_text())


def save(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n")
    temporary.replace(path)


def roster():
    plan = read(EMPIRICAL / "protocol.json")
    cal = read(EMPIRICAL / "calibration.json")
    original = read(EMPIRICAL / "inference_protocol.json")
    pilot, selected = read(PILOT / "protocol.json"), read(SELECTED / "protocol.json")
    weight = Path(read(SELECTION)["weight"])
    if (plan["checkpoint_sha256"] != sha(PILOT_WEIGHT) or pilot["checkpoint_sha256"] != sha(PILOT_WEIGHT)
            or selected["checkpoint_sha256"] != sha(weight) or selected["selection_sha256"] != sha(SELECTION)
            or original["cohort"] != sha(EMPIRICAL / "protocol.json")
            or original["calibration"] != sha(EMPIRICAL / "calibration.json")
            or cal["protocol_sha256"] != original["cohort"] or not plan["speaker_disjoint"]
            or plan["evaluation"][:1] != pilot["cohort"] or pilot["cohort"] != selected["cohort"]):
        raise ValueError("Unmatched steering, speaker-disjoint dialogue or checkpoint")
    scenes = {}
    for p in sorted(SELECTED.glob("*/complete.json")):
        s = read(p)
        old = read(PILOT / p.parent.name / p.name)
        emp = read(EMPIRICAL / "recordings" / (p.parent.name + ".json"))
        if (s["source_path"] != old["source_path"] or s["source_path"] != emp["recorded_path"]
                or s["input_sha256"] != plan["file_map"][s["source_path"]]
                or s["input_sha256"] != old["input_sha256"] or s["input_sha256"] != emp["input_sha256"]
                or s["protocol_sha256"] != sha(SELECTED / "protocol.json")
                or old["protocol_sha256"] != sha(PILOT / "protocol.json")
                or emp["protocol_sha256"] != sha(EMPIRICAL / "inference_protocol.json")
                or s["session"] != selected["cohort"][0] or s["session"] != emp["session"]
                or [(t["slot"], t["clean_path"]) for t in s["targets"]] !=
                   [(t["slot"], t["clean_path"]) for t in old["targets"]]):
            raise ValueError(f"Unmatched physical replay or target ordering: {p}")
        scenes[p.parent.name] = (s, old, emp)
    if len(scenes) != 4 or any(len(s["targets"]) != 3 for s, _, _ in scenes.values()):
        raise ValueError("Expected all four placements with three targets each")
    return scenes, weight, plan, cal


def extract(out):
    import soundfile as sf
    import torch
    from baselines.patse.session_inference import extract_session
    from baselines.patse.supervised_inference import load_supervised

    scenes, weight, plan, cal = roster()
    delays = {(r["location"], r["speaker"]): r["pair_delay_samples"] for r in cal["profiles"]
              if r["within_diameter_and_one_sample"]}
    if len(delays) != 12:
        raise ValueError("Incomplete empirical steering calibration")
    torch.set_num_threads(2)
    torch.manual_seed(2026)
    model, _ = load_supervised(weight, "cpu")
    freq = torch.arange(model.win // 2 + 1) * 16000 / model.win
    for name, (s, _, _) in scenes.items():
        folder = out / name
        folder.mkdir(exist_ok=True, parents=True)
        raw = Path("data_external/libri_replay_doa") / plan["dataset_revision"] / s["source_path"]
        if sha(raw) != s["input_sha256"]:
            raise ValueError(f"Changed original audio: {raw}")
        mix, sr = sf.read(raw, always_2d=True, dtype="float32")
        if sr != 16000 or mix.shape[1] != 4:
            raise ValueError("Expected the physical four-channel replay at 16 kHz")
        x = torch.from_numpy(mix.T.copy())
        for t in s["targets"]:
            slot = t["slot"]
            wav = folder / (slot + ".wav")
            receipt = folder / (slot + ".json")
            parameters = dict(input_sha256=sha(raw), checkpoint_sha256=sha(weight),
                              calibration_sha256=sha(EMPIRICAL / "calibration.json"), slot=slot,
                              delay=delays[s["location"], slot], device="cpu", seed=2026, runner_sha256=sha(__file__))
            if receipt.is_file():
                record = read(receipt)
                if record["parameters"] != parameters or record["output_sha256"] != sha(wav):
                    raise ValueError(f"Conflicting stream: {receipt}")
                continue
            phase = -2 * torch.pi * torch.tensor(parameters["delay"], dtype=torch.float32)[:, None] * freq / sr
            signal, chunks = extract_session(model, x, phase[None], seam_policy="midpoint_cut_with_zero_tail_padding")
            if signal.shape != (1, len(mix)):
                raise ValueError("Separator changed the recording clock")
            sf.write(wav, signal[0].numpy(), sr, subtype="FLOAT")
            save(receipt, dict(parameters=parameters, output_sha256=sha(wav), windows=len(chunks["chunks"])))
            print(name, slot, flush=True)


def streams(scenes, fourth):
    protocols = {p:read(p / "protocol.json") for p in (PILOT, SELECTED, EMPIRICAL)}
    for name, (s, old, emp) in scenes.items():
        for t, prior in zip(s["targets"], old["targets"], strict=True):
            slot = t["slot"]
            for label, base, wave, data in (
                ("pilot_empirical", EMPIRICAL, EMPIRICAL / "examples" / s["location"] / (slot + ".wav"), emp["asr"][slot]),
                ("pilot_geometry", PILOT, PILOT / name / (slot + ".wav"), read(PILOT / name / (slot + "_silero_whisper.json"))),
                ("selected_geometry", SELECTED, SELECTED / name / (slot + ".wav"), read(SELECTED / name / (slot + "_silero_whisper.json"))),
            ):
                expected = {EMPIRICAL:emp["targets"][slot]["sha256"], PILOT:prior["sha256"], SELECTED:t["sha256"]}[base]
                if expected != sha(wave) or data["input_sha256"] != expected:
                    raise ValueError(f"Transcript/wave mismatch: {wave}")
                yield name, slot, t["clean_path"], label, protocols[base]["checkpoint_sha256"], wave, data
            if fourth:
                wave = fourth / name / (slot + ".wav")
                meta = read(wave.with_suffix(".json"))
                if (meta["output_sha256"] != sha(wave) or meta["parameters"]["checkpoint_sha256"] != protocols[SELECTED]["checkpoint_sha256"]
                        or meta["parameters"]["input_sha256"] != s["input_sha256"] or meta["parameters"]["slot"] != slot
                        or meta["parameters"]["calibration_sha256"] != sha(EMPIRICAL / "calibration.json")):
                    raise ValueError(f"Wrong controlled separator output: {wave}")
                yield name, slot, t["clean_path"], "selected_empirical", protocols[SELECTED]["checkpoint_sha256"], wave, None


def compare(out, controlled):
    from meeteval.wer.wer.cp import cp_word_error_rate
    from meeteval.wer.wer.siso import siso_word_error_rate
    from baselines.patse.transcribe import TargetTranscriber, WHISPER_FILES

    scenes, _, _, _ = roster()
    refs = {r["path"]:r for r in map(json.loads, CLEAN.read_text().splitlines())}
    asr_hash = sha(WHISPER / "model.bin")
    config = sha(ASR_CONFIG)
    if asr_hash != WHISPER_FILES["model.bin"] or config != read(EMPIRICAL / "inference_protocol.json")["whisper_config_sha256"]:
        raise ValueError("Unexpected Whisper release")
    model = None
    rows = defaultdict(dict)
    out.mkdir(exist_ok=True, parents=True)
    for name, slot, source, arm, weight, wave, hyp in streams(scenes, controlled):
        if controlled:
            if not arm.startswith("selected_"):
                continue
            folder = out / arm / name
            folder.mkdir(exist_ok=True, parents=True)
            receipt = folder / (slot + ".json")
            if not receipt.exists():
                if model is None:
                    model = TargetTranscriber(WHISPER, device="cpu")
                h = model.recognize(wave)
                h.update(checkpoint_sha256=asr_hash, config_sha256=config, device="cpu", compute_type="float32")
                save(receipt, h)
            hyp = read(receipt)
            if (hyp["input_sha256"] != sha(wave) or hyp["device"] != "cpu" or hyp["compute_type"] != "float32"):
                raise ValueError(f"Unmatched independent ASR output: {receipt}")
        if (arm != "pilot_empirical" and (hyp["checkpoint_sha256"] != asr_hash or hyp["config_sha256"] != config)):
            raise ValueError(f"Decoder identity mismatch: {wave}")
        rows[name, arm][slot] = dict(ref=refs[source]["reference"], hyp=hyp["hypothesis"], source=source,
                                     wave_sha256=sha(wave), separator_sha256=weight)
    counts = {}
    per_scene = {}
    for (name, arm), targets in rows.items():
        ref = {s:" ".join(t["ref"]) for s,t in targets.items()}
        hyp = {s:" ".join(t["hyp"]) for s,t in targets.items()}
        cp = cp_word_error_rate(ref, hyp)
        fixed = sum(siso_word_error_rate(ref[s], hyp[s]).errors for s in ref)
        group = counts.setdefault(arm, dict(words=0, cp_errors=0, attributed_errors=0, placements=0,
                                            separator_sha256=targets["spk0"]["separator_sha256"]))
        group["placements"] += 1
        group["words"] += cp.length
        group["cp_errors"] += cp.errors
        group["attributed_errors"] += fixed
        per_scene.setdefault(name, {})[arm] = dict(words=cp.length, cp_errors=cp.errors, attributed_errors=fixed,
            assignment=cp.assignment, targets=targets)
    if any(g["placements"] != 4 or g["words"] != 1532 for g in counts.values()) or len(counts) != (2 if controlled else 3):
        raise ValueError("Missing a registered placement, target, or experimental condition")
    for g in counts.values():
        g.update(cpWER_percent=100*g["cp_errors"]/g["words"], attributed_WER_percent=100*g["attributed_errors"]/g["words"])
    result = dict(distinct_dialogues=1, asr_checkpoint_sha256=asr_hash, config_sha256=config, scorer="MeetEval cpWER and fixed-target SISO",
                  source_references_sha256=sha(CLEAN), calibration_sha256=sha(EMPIRICAL/"calibration.json"), scores=counts,
                  recognition="All 24 controlled waveforms freshly decoded on CPU in float32" if controlled else "Archived CUDA recognition; all 36 waveforms and hypotheses rechecked",
                  scenes=per_scene)
    save(out/"score.json", result)
    print(json.dumps(counts), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["extract", "score"])
    parser.add_argument("out", type=Path)
    parser.add_argument("--controlled-waves", type=Path)
    args = parser.parse_args()
    if args.action == "extract":
        extract(args.out)
    else:
        compare(args.out, args.controlled_waves)
