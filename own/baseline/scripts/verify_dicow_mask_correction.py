"""Re-score all AMI meetings after replacing the decodes whose release masks changed."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import soundfile as sf

from common.file_hash import sha256_file
from evaluation.rebuild.benchmark import registered_ids


def read(path):
    return json.loads(path.read_text())


def pcm_identity(original, lossless, frames):
    h = hashlib.sha256()
    with sf.SoundFile(original) as wav, sf.SoundFile(lossless) as flac:
        for src in (wav, flac):
            if (src.samplerate, src.channels, src.frames) != (16000, 1, frames):
                raise ValueError(f"Wrong sample clock for {original}")
        for x,y in zip(wav.blocks(blocksize=131072,dtype="int32"), flac.blocks(blocksize=131072,dtype="int32"), strict=True):
            if not np.array_equal(x,y):
                raise ValueError(f"Different physical samples in {original} and {lossless}")
            h.update(x.astype("<i4", copy=False).tobytes())
    return h.hexdigest()


def verify(b, output, scorer):
    audit = b.parent
    track = Path("results/reproduction/track_a")
    roster = {m["session"]:m for m in read(Path("docs/rebuild/ami_sdm.json"))}
    mask_path = b/"dicow_conditioning.json"
    masks = read(mask_path)["meetings"]
    if roster.keys() != registered_ids("ami") or masks.keys() != roster.keys() or len(roster) != 16:
        raise ValueError("Incomplete AMI condition")
    changed = {sid for sid,r in masks.items() if r["changed_cells"]}
    ck = Path("checkpoints/dicow_v3_3_turbo/model.safetensors")
    weights = {ck.name:sha256_file(ck)}
    storage = sha256_file("baselines/dicow/ctc_storage.py")
    protocol = dict(decoder="dicow_v3_beam_joint_diar", target_batch=2, dtype="torch.bfloat16", device="cuda",
                    ctc_weight=.2, num_beams=5, model_sha256=weights, mask_precision="author_rttm_milliseconds")
    sup = Path("data_external/ami_sdm/EMMA_single_channel_real_diar_ami-sdm.json")
    archived_score = read(b/"dicow-archived-score.json")
    if sha256_file(sup) != archived_score["supervisions_sha256"]:
        raise ValueError("Different original EMMA supervisions")
    rows = {}
    with tempfile.TemporaryDirectory() as temp:
        stage = Path(temp)
        hyps = stage/"hypotheses"
        hyps.mkdir()
        for sid, original in sorted(roster.items()):
            name = sid + ".json"
            wav = Path(".runtime/repro16_pristine_ami")/(sid+".wav")
            flac = Path(original["local"])
            if sha256_file(wav)!=original["original_sha256"] or sha256_file(flac)!=original["local_sha256"]:
                raise ValueError(f"Wrong source audio at {sid}")
            pcm = pcm_identity(wav, flac, original["frames"])
            oldmask = Path("results/rebuild/ami_diarizen_v1")/name
            compared_mask = audit/"diarizen-v1"/name
            newmask = audit/"diarizen-v1-release"/name
            cond = masks[sid]["conditions"]
            if (read(oldmask)["segments"]!=read(compared_mask)["segments"]
                    or [sha256_file(p) for p in (compared_mask,newmask)]!=[c["input_sha256"] for c in cond]
                    or any(not c["independent_matches_at_decoder_precision"] for c in cond)
                    or (cond[0]["decoder_mask_sha256"]!=cond[1]["decoder_mask_sha256"])!=(sid in changed)):
                raise ValueError(f"Unverified decoder mask at {sid}")
            old_path = track/"dicow_turbo"/name
            old = read(old_path)
            expected = protocol | dict(session=sid, audio_seconds=original["frames"]/16000)
            if (any(old[k]!=v for k,v in expected.items()) or old["mask_sha256"]!=sha256_file(oldmask)
                    or old["source_sha256"]!=sha256_file(flac)):
                raise ValueError(f"Different archived decoder settings or input {sid}")
            checked = []
            chosen = old_path
            for folder in (b/"dicow_release_alt/meetings", audit/"dicow-release-compact"):
                path = folder/name
                if not path.is_file():
                    continue
                new = read(path)
                if (any(new[k]!=v for k,v in expected.items()) or new["source_sha256"]!=sha256_file(wav)
                        or new["mask_sha256"]!=sha256_file(newmask) or new["ctc_storage_sha256"]!=storage):
                    raise ValueError(f"Different corrected decoder settings or input {sid}")
                checked.append(dict(path=str(path), sha256=sha256_file(path),
                                    timed_transcript_equal=(new["timed_streams"]==old["timed_streams"]),
                                    tokenizer_transcript_equal=(new["tokenizer_streams"]==old["tokenizer_streams"])))
                if sid in changed and chosen == old_path:
                    chosen = path
            if sid in changed and chosen == old_path:
                raise ValueError(f"Missing fresh decode with the changed BF16 mask {sid}")
            os.symlink(chosen.resolve(), hyps/name)
            rows[sid] = dict(pcm_sha256=pcm, frames=original["frames"], decoder_mask_changed=sid in changed,
                             before_mask=cond[0]["decoder_mask_sha256"], after_mask=cond[1]["decoder_mask_sha256"],
                             archived_path=str(old_path), archived_sha256=sha256_file(old_path),
                             scored_path=str(chosen), scored_sha256=sha256_file(chosen), fresh_decodes=checked)
        score_path = stage/"score.json"
        command = [str(scorer), "-c", 'import runpy,sys;sys.path.append(".venv/lib/python3.11/site-packages");runpy.run_module("evaluation.rebuild.dicow_timed_score",run_name="__main__")',
                   str(sup), str(hyps), str(score_path), "--complete"]
        subprocess.run(command, check=True, env=os.environ | {"PYTHONPATH":".runtime/dicow_wer_ref"})
        score = read(score_path)
    if (not score["complete"] or score["meetings"].keys()!=roster.keys() or score["supervisions_sha256"]!=sha256_file(sup)):
        raise ValueError("Incomplete corpus re-score")
    totals = {}
    for label, value in (("before", archived_score), ("after",score)):
        refs = sum(r["words"] for r in value["meetings"].values())
        errors = sum(r["tcp_errors"] for r in value["meetings"].values())
        totals[label] = dict(reference_words=refs, tcp_errors=errors, tcpWER_percent=100*errors/refs)
    result = dict(complete_score=True, fresh_decode_of_every_meeting=False, changed_mask_sessions=sorted(changed),
                  total_distinct_fresh_sessions=sum(bool(r["fresh_decodes"]) for r in rows.values()),
                  actual_rerun_for_every_changed_mask=True, reused_equal_mask_sessions=len(roster)-len(changed),
                  model_sha256=weights, scorer_sha256=sha256_file("evaluation/rebuild/dicow_timed_score.py"),
                  correction_evidence_sha256=sha256_file(mask_path), totals=totals, sessions=rows, full_score=score)
    with output.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(totals, "distinct freshly decoded", result["total_distinct_fresh_sessions"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("proof_directory", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--scorer-python", default=Path(".venv-gpu/bin/python"), type=Path)
    a=p.parse_args()
    verify(a.proof_directory, a.output, a.scorer_python)
