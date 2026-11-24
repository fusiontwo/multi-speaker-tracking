"""Recompute LibriCSS utterance-wise WER using native Kaldi alignments for both streams."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import subprocess
import tempfile

from common.file_hash import sha256_file
from evaluation.rebuild.benchmark import registered_ids


def native_errors(binary, folder, stream):
    out = folder / f"alignment_{stream}"
    subprocess.run([binary, "ark:" + str(folder/"reference"), "ark:" + str(folder/stream),
                    "ark,t:" + str(out)], check=True)
    errors = {}
    for line in out.read_text().splitlines():
        uid, *tokens = line.split()
        if uid in errors or tokens[2::3] != [";"] * len(tokens[2::3]) or len(tokens) % 3 != 2:
            raise ValueError(f"Unexpected Kaldi alignment for {uid}")
        left, right = tokens[::3], tokens[1::3]
        errors[uid] = (sum(x != "<eps>" for x in left), sum(x != y for x, y in zip(left, right, strict=True)))
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("inputs", "batches", "manifest", "prior_score", "align_text", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    inputs = [json.loads(line) for line in args.inputs.read_text().splitlines()]
    ref = {r["utterance_id"]: r for r in inputs}
    meetings = {uid.rsplit("_utterance_", 1)[0] for uid in ref}
    expected = {s for s in registered_ids("libricss") if "_session0_" not in s}
    lock = json.loads(args.manifest.read_text())
    old = json.loads(args.prior_score.read_text())
    if (meetings != expected or len(meetings) != 54 or len(inputs) != len(ref) or len(ref) != 4479
            or old["inputs_sha256"] != sha256_file(args.inputs) or old["batch_manifest_sha256"] != sha256_file(args.manifest)):
        raise ValueError("Different test or decode inputs")
    hypotheses = {}
    energy = {}
    for part, sha in lock["batch_files"].items():
        file = args.batches / part
        if sha256_file(file) != sha:
            raise ValueError(f"Changed decoding batch {part}")
        batch = json.loads(file.read_text())
        if batch["key"]["weight"] != old["checkpoint_sha256"]:
            raise ValueError("Different separator")
        for row in batch["rows"]:
            key = row["uid"]
            if key in hypotheses or row["source_sha256"] != ref[key]["audio_sha256"] or len(row["hypotheses"]) != 2:
                raise ValueError(f"Changed waveform or alignment {key}")
            hypotheses[key] = row["hypotheses"]
            energy[key] = max(range(2), key=row["energy"].__getitem__)
    if hypotheses.keys() != ref.keys():
        raise ValueError("Incomplete decoding")
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        for name in ("reference", "0", "1"):
            with (work/name).open("w") as f:
                for uid in sorted(ref):
                    words = ref[uid]["reference"] if name == "reference" else hypotheses[uid][int(name)]
                    if any(w == "<eps>" or len(w.split()) != 1 for w in words):
                        raise ValueError(f"Invalid symbol in {uid}")
                    print(uid, *words, file=f)
        alignments = [native_errors(args.align_text, work, str(s)) for s in range(2)]
    if any(a.keys() != ref.keys() for a in alignments):
        raise ValueError("Missing Kaldi alignments")
    groups = defaultdict(Counter)
    rows = []
    for uid in sorted(ref):
        words = len(ref[uid]["reference"])
        if any(a[uid][0] != words for a in alignments):
            raise ValueError(f"Different reference length in {uid}")
        errors = [a[uid][1] for a in alignments]
        group = groups[uid.split("_session")[0]]
        group.update(utterances=1, words=words, oracle_errors=min(errors), energy_errors=errors[energy[uid]])
        rows.append([uid, words, *errors, energy[uid]])
    for name, group in groups.items():
        if any(old["conditions"][name][key] != value for key, value in group.items()):
            raise ValueError(f"Native Kaldi disagrees with prior edit-distance counts in {name}")
    args.output.mkdir(exist_ok=False, parents=True)
    paired = args.output / "per_utterance.tsv"
    with paired.open("w", newline="") as f:
        writer = csv.writer(f, delimiter="\t", lineterminator="\n")
        writer.writerow(["utterance", "words", "stream0_errors", "stream1_errors", "higher_energy_stream"])
        writer.writerows(rows)
    result = dict(utterances=len(rows), meetings=len(meetings), conditions=groups, per_utterance_sha256=sha256_file(paired),
                  checkpoint_sha256=old["checkpoint_sha256"], align_text_sha256=sha256_file(args.align_text),
                  input_sha256=sha256_file(args.inputs), manifest_sha256=sha256_file(args.manifest),
                  scoring_protocol="LibriCSS section 3.3.2: minimum word errors across both fixed transcripts of each utterance. "
                                   "Reference used after separation and ASR. Energy selection retained as a separate diagnostic.",
                  source="https://arxiv.org/pdf/2001.11482", paper="https://arxiv.org/pdf/2307.16516")
    (args.output / "score.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
