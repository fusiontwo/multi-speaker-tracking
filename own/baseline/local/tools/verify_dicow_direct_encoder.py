"""Trace direct and reference-mapped target masks through the released acoustic model."""
from collections import Counter
import csv
import gzip
import hashlib
import json
import subprocess

import numpy as np
import torch
from transformers import WhisperFeatureExtractor

from dicow_runs import aligned_path, base, predicted_path, root
from verify_dicow_sdm_conditioning import LhotseLongFormDataset, load_cutsets, read, sha, src
from models.dicow.modeling_dicow import DiCoWForConditionalGeneration


def compare_full_control(controls):
    uri = controls["minimum_cases"]["mapped_control"]["uri"]
    mapping = controls["records"][uri]["new_to_old"]
    hypotheses, reports, references = [], [], []
    for tag in ("diar", "diar-direct"):
        group = root / "outputs" / f"dicow-ami-sdm-{tag}-ctc-native/group-00000"
        attempt, = [p.parent for p in group.glob("attempt-*/completed.json")]
        complete = read(attempt / "completed.json")
        sheet = attempt / complete["report"]
        assert sha(sheet) == complete["sha256"]
        with sheet.open() as stream:
            row, = csv.DictReader(stream)
        assert row["session_id"] == "sdm_" + uri
        hyp = sheet.parent / "wer" / row["session_id"] / "tcp_wer_hyp.json"
        segments = read(hyp)
        with gzip.open(attempt / "reference.jsonl.gz") as stream:
            references.append(hashlib.file_digest(stream, "sha256").hexdigest())
        hypotheses.append(Counter((r["start_time"], r["end_time"], r["words"],
                                   mapping[r["speaker"]] if tag == "diar-direct" else r["speaker"]) for r in segments))
        reports.append(dict(folder=str(attempt), report_sha256=sha(sheet), hypothesis_sha256=sha(hyp),
                            reference_sha256=sha(attempt / "reference.jsonl.gz"),
                            timed_segments=len(segments),
                            counts={k:int(row["tcp_" + k]) for k in ("errors", "length", "insertions", "deletions", "substitutions")}))
    assert references[0] == references[1] and reports[0]["counts"] == reports[1]["counts"] and hypotheses[0] == hypotheses[1]
    return dict(uri=uri, old=reports[0], corrected=reports[1],
                uncompressed_reference_sha256=references[0],
                scope="One whole meeting, after matching the physical speakers for transcript comparison.")


def digest(value):
    return hashlib.sha256(value.detach().contiguous().numpy().tobytes()).hexdigest()


@torch.inference_mode()
def forward(model, dataset, cut, speaker):
    features, _ = dataset.get_features(cut)
    mask = torch.as_tensor(dataset.get_stno_mask(cut, speaker)).T.unsqueeze(0).float()
    stages = dict(features=features)
    encoder = model.get_encoder()

    def capture(_module, inputs, output):
        stages["before_initial_fddt"] = inputs[0].detach()
        stages["after_initial_fddt"] = output.detach()

    handle = encoder.initial_fddt.register_forward_hook(capture)
    try:
        encoded = encoder(features.unsqueeze(0), stno_mask=mask).last_hidden_state
    finally:
        handle.remove()
    stages["after_encoder"] = encoded
    ctc = encoder.lm_head(encoder.possibly_update_last_hidden_states(encoded))
    stages["ctc_argmax"] = ctc.argmax(-1)
    start = torch.tensor([[model.config.decoder_start_token_id]])
    decoded = model.model.decoder(input_ids=start, encoder_hidden_states=encoded, use_cache=False)
    stages["decoder_start_logits"] = model.proj_out(decoded.last_hidden_state)
    return mask, stages


def main():
    torch.set_num_threads(2)
    controls = read(base / "evidence/inputs/dicow-direct-predicted-ids.json")
    checkpoint = root / "models/dicow"
    pin = read(base / "locks/hub.json")["dicow"]
    assert sha(checkpoint / "model.safetensors") == pin["files"]["model.safetensors"]["sha256"]
    files = ["src/models/dicow/encoder.py", "src/models/dicow/modeling_dicow.py",
             "src/models/dicow/FDDT.py", "src/models/containers.py", "src/data/local_datasets.py"]
    for file in files:
        assert subprocess.check_output(["git", "-C", src, "show", controls["source"] + ":" + file]) == (src / file).read_bytes()
    extractor = WhisperFeatureExtractor.from_pretrained(checkpoint, local_files_only=True)
    datasets = []
    for manifest in [aligned_path("ami-sdm"), predicted_path("ami-sdm")]:
        cuts = load_cutsets([str(manifest)], False)[0]
        datasets.append((LhotseLongFormDataset(cuts, feature_extractor=extractor), cuts))
    model = DiCoWForConditionalGeneration.from_pretrained(checkpoint, local_files_only=True)
    model.post_init()
    model.eval()
    results = {}
    for case, spec in controls["minimum_cases"].items():
        masks, runs, waves = [], [], []
        for (ds, cuts), speaker in zip(datasets, spec["speakers"], strict=True):
            recording, = [c for c in cuts if c.recording.id == "sdm_" + spec["uri"]]
            cut = recording.truncate(offset=spec["offset"], duration=30.0, preserve_id=True)
            waves.append(hashlib.sha256(np.ascontiguousarray(cut.load_audio()).tobytes()).hexdigest())
            mask, stages = forward(model, ds, cut, speaker)
            masks.append(mask)
            runs.append(stages)
        assert waves[0] == waves[1]
        assert (masks[0] != masks[1]).any(dim=1).sum().item() == spec["different_mask_frames"]
        comparisons = {}
        for key in runs[0]:
            original, corrected = (r[key] for r in runs)
            diff = (corrected - original).abs()
            comparisons[key] = dict(shape=list(original.shape), aligned_sha256=digest(original),
                                    predicted_sha256=digest(corrected), changed_values=int(diff.count_nonzero()),
                                    max_abs_difference=diff.max().item())
            if key in ("before_initial_fddt", "after_initial_fddt", "after_encoder"):
                comparisons[key]["changed_frames"] = int(diff.any(-1).count_nonzero())
            if key == "ctc_argmax":
                comparisons[key]["aligned_token_ids"] = original.flatten().tolist()
                comparisons[key]["predicted_token_ids"] = corrected.flatten().tolist()
        assert comparisons["features"]["changed_values"] == comparisons["before_initial_fddt"]["changed_values"] == 0
        assert comparisons["after_initial_fddt"]["changed_frames"] == spec["different_mask_frames"]
        if case == "mapped_control":
            assert all(r["changed_values"] == 0 for r in comparisons.values())
        else:
            assert comparisons["after_encoder"]["changed_values"] and comparisons["decoder_start_logits"]["changed_values"]
        results[case] = dict(**spec, waveform_float32_sha256=waves[0], stages=comparisons)
    report = dict(source=controls["source"], source_sha256={f:sha(src / f) for f in files},
                  checkpoint_revision=pin["revision"], weights_sha256=pin["files"]["model.safetensors"]["sha256"],
                  torch=torch.__version__, device="cpu", dtype=str(model.dtype), cases=results,
                  full_meeting_control=compare_full_control(controls),
                  scope="Two paired raw 30-second windows at FP32. Fixed decoder start token. No beam search or benchmark score.")
    (base / "evidence/inputs/dicow-direct-encoder-control.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
