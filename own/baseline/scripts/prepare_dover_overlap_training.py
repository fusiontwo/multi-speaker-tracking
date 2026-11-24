"""Prepare the author Kaldi overlap targets and 40-D features for all 137 AMI training recordings."""
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import shlex
import subprocess
import tempfile
import time

import soundfile as sf

from common.file_hash import sha256_file


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("recipe", "kaldi_bin", "legacy_python", "audio", "annotations", "work", "evidence"):
        p.add_argument(name, type=Path)
    p.add_argument("--wait-for-downloads", action="store_true")
    p.add_argument("--nxt-reference", type=Path, help="Verified v1.6.2 transcriber train/dev/eval export directory")
    p.add_argument("--reuse-feature-work", type=Path, help="Reuse verified native MFCCs already computed from the same originals")
    args = p.parse_args()
    recipe, binary, audio, ann, work, evidence = [path.resolve() for path in
        (args.recipe, args.kaldi_bin, args.audio, args.annotations, args.work, args.evidence)]
    python = args.legacy_python.absolute()
    work.mkdir(exist_ok=True, parents=True)
    (work/"rooms").mkdir(exist_ok=True)
    dataset = json.loads((ann/"dataset.json").read_text())
    roster = sorted(dataset["splits"]["train"]["annotated"])
    ref = ann/"train/rttm.annotation"
    if len(roster) != 137 or sha256_file(ref) != dataset["splits"]["train"]["rttm_sha256"]:
        raise ValueError("AMI training labels do not match the source recipe")
    if args.nxt_reference:
        nxt = args.nxt_reference.resolve()
        comparison = json.loads((nxt/"comparison.json").read_text())
        ref = nxt/"train.rttm"
        if not (comparison["exact"] == comparison["author"] == comparison["reconstructed"] == 8247
                and comparison["splits"]["train"]["sessions"] == len(roster)
                and comparison["splits"]["train"]["sha256"] == sha256_file(ref)):
            raise ValueError("Transcriber label provenance differs from the paper reference")
    cfg = recipe/"conf/mfcc_hires.conf"
    env = dict(os.environ, PATH=f"{binary}:{os.environ['PATH']}", LC_ALL="C")
    def run(command, **kwargs):
        subprocess.run(command, check=True, env=env, cwd=recipe, **kwargs)
    ovl = work/"overlap.rttm"
    with ovl.open("wb") as dest:
        run([python, "steps/overlap/get_overlap_segments.py", ref], stdout=dest)
    labels = defaultdict(list)
    for line in ovl.read_text().splitlines(keepends=True):
        labels[line.split()[1]].append(line)
    if set(labels) != set(roster):
        raise ValueError("Native overlap segments and declared train split differ")
    receipts = {}
    while len(receipts) < len(roster):
        progress = False
        for sid in roster:
            if sid in receipts or not (audio/(sid+".json")).is_file():
                continue
            source_room = args.reuse_feature_work.resolve()/"rooms"/sid if args.reuse_feature_work else None
            if source_room and not (source_room/"complete.json").is_file():
                continue
            room = work/"rooms"/sid
            room.mkdir(exist_ok=True)
            proof = room/"complete.json"
            pcm = audio/(sid+".flac")
            src = json.loads((audio/(sid+".json")).read_text())
            if src["flac_sha256"] != sha256_file(pcm):
                raise ValueError(f"Changed training sound: {sid}")
            if not proof.exists():
                with tempfile.TemporaryDirectory(dir=room) as scratch:
                    (room/"segments.rttm").write_text("".join(labels[sid]))
                    (room/"spk2utt").write_text(f"{sid} {sid}\n")
                    if source_room:
                        borrowed = json.loads((source_room/"complete.json").read_text())
                        if borrowed["wav_sha256"] != src["wav_sha256"]:
                            raise ValueError(f"Feature and supervision recordings differ for {sid}")
                        for name in ("feats.ark","cmvn.ark","feats.scp","cmvn.scp","frames"):
                            source_file = source_room/name
                            if name in borrowed["files"] and sha256_file(source_file) != borrowed["files"][name]:
                                raise ValueError(f"Native training archive changed: {source_file}")
                            target = room/name
                            if target.exists():
                                if not target.samefile(source_file):
                                    raise ValueError(f"Different existing training source: {target}")
                            else:
                                os.link(source_file, target)
                    else:
                        wav = Path(scratch)/"wave.wav"
                        with sf.SoundFile(pcm) as inp, sf.SoundFile(wav, "w", 16000, 1, subtype="PCM_16") as dest:
                            for block in inp.blocks(blocksize=65536, dtype="int16"):
                                dest.write(block)
                        scp = Path(scratch)/"wav.scp"
                        scp.write_text(f"{sid} {wav}\n")
                        # One native process per room isolates the feature dither random state.
                        run(["bash", "-o", "pipefail", "-c",
                             'compute-mfcc-feats --config="$1" scp:"$2" ark:- | copy-feats --compress=true --write-num-frames=ark,t:"$3/frames" ark:- ark,scp:"$3/feats.ark,$3/feats.scp"',
                             "kaldi", cfg, scp, room])
                        run(["compute-cmvn-stats", f"--spk2utt=ark:{room}/spk2utt",
                             f"scp:{room}/feats.scp", f"ark,scp:{room}/cmvn.ark,{room}/cmvn.scp"])
                    run(["bash", "-o", "pipefail", "-c",
                         '"$1" steps/overlap/get_overlap_targets.py "$2/frames" "$2/segments.rttm" - | copy-feats ark,t:- ark,scp:"$2/targets.ark,$2/targets.scp"',
                         "kaldi", python, room])
                    frames = int((room/"frames").read_text().split()[1])
                    expected = 1 + (src["frames"] - 400)//160
                    if frames != expected:
                        raise ValueError(f"MFCC frame count for {sid}: {frames} vs {expected}")
                    for key, dimension in (("targets", 3), ("feats", 40)):
                        dim = subprocess.check_output([binary/"feat-to-dim", f"scp:{room}/{key}.scp", "-"], env=env)
                        if int(dim) != dimension:
                            raise ValueError(f"Wrong {key} width for {sid}")
                    provenance = dict(wav_sha256=src["wav_sha256"], frames=frames, overlap_labels_sha256=sha256_file(room/"segments.rttm"),
                                      files={f.name: sha256_file(f) for f in room.glob("*.ark")})
                    staged = Path(scratch)/"complete.json"
                    staged.write_text(json.dumps(provenance, indent=2)+"\n")
                    staged.replace(proof)
            r = json.loads(proof.read_text())
            if src["wav_sha256"] != r["wav_sha256"] or any(sha256_file(room/k)!=v for k,v in r["files"].items()):
                raise ValueError(f"Source or training archive differs for {sid}")
            if args.nxt_reference and r.get("overlap_labels_sha256") != sha256_file(room/"segments.rttm"):
                raise ValueError(f"Supervision provenance differs for {sid}")
            receipts[sid] = r
            progress = True
            print(f"{sid} {len(receipts)}/{len(roster)} train", flush=True)
        if len(receipts) < len(roster) and not progress:
            if not args.wait_for_downloads:
                raise FileNotFoundError(f"{len(roster)-len(receipts)} training WAVs pending")
            time.sleep(15)
    data = work/"data/train_ovl_whole"
    targets = work/"exp/overlap_1a"
    for folder in (data,targets):
        folder.mkdir(parents=True, exist_ok=True)
    for filename, key, folder in [("feats.scp","feats.scp",data),("cmvn.scp","cmvn.scp",data),
                                   ("frames","utt2num_frames",data),("spk2utt","spk2utt",data),
                                   ("spk2utt","utt2spk",data),("targets.scp","targets.scp",targets)]:
        (folder/key).write_text("".join((work/"rooms"/sid/filename).read_text() for sid in roster))
    # A streaming ffmpeg WAV has no seekable duration header. Provide the measured
    # sample duration from the losslessly verified source for Kaldi's egs recipe.
    (data/"utt2dur").write_text("".join(f"{sid} {sf.info(audio/(sid+'.flac')).frames/16000:.7f}\n" for sid in roster))
    (data/"frame_shift").write_text("0.01\n")
    (data/"wav.scp").write_text("".join(f"{sid} ffmpeg -nostdin -loglevel error -i {shlex.quote(str(audio/(sid+'.flac')))} -f wav - |\n" for sid in roster))
    evidence.write_text(json.dumps(dict(training_only=True, sessions=receipts,
        frames=sum(r["frames"] for r in receipts.values()), labels_sha256=sha256_file(ref), mfcc_config_sha256=sha256_file(cfg),
        target_program_sha256=sha256_file(recipe/"steps/overlap/get_overlap_targets.py")),indent=2)+"\n")


if __name__ == "__main__":
    main()
