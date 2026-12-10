"""Audit speaker counting against the pinned NeMo implementation on full newly decoded splits."""
import hashlib
import json
from pathlib import Path

from nemo.collections.asr.parts.utils.diarization_utils import get_num_of_spk_from_labels
from nemo.collections.asr.parts.utils.speaker_utils import rttm_to_labels

base = Path(__file__).resolve().parents[1]
root = (base/".artifacts").resolve()
report = {}
for score in sorted((root/"outputs").glob("nemo-*/score.json")):
    folder = score.parent
    saved = json.loads(score.read_text())
    if saved["recordings"] not in (16, 20, 160):
        continue
    recordings = []
    for line in (folder/"audio.jsonl").read_text().splitlines():
        row = json.loads(line)
        uid = Path(row["audio_filepath"]).stem
        ref = Path(row["rttm_filepath"])
        hyp = folder/"rttm"/(uid+".rttm")
        gold = get_num_of_spk_from_labels(rttm_to_labels(str(ref)))
        pred = get_num_of_spk_from_labels(rttm_to_labels(str(hyp)))
        recordings.append(dict(uid=uid, reference=gold, prediction=pred,
                               raw_hyp_sha256=hashlib.sha256(hyp.read_bytes()).hexdigest()))
    assert len(recordings) == len({r["uid"] for r in recordings}) == saved["recordings"]
    errors = [abs(r["reference"]-r["prediction"]) for r in recordings]
    sca = 100*errors.count(0)/len(errors)
    mae = sum(errors)/len(errors)
    report[folder.name] = dict(released_function_SCA_percent=sca, released_function_MAE=mae,
                               SCA_minus_prior=sca-saved["SCA_percent"], MAE_minus_prior=mae-saved["speaker_count_MAE"],
                               recordings=recordings)
    print(folder.name, sca, mae, sca-saved["SCA_percent"], mae-saved["speaker_count_MAE"])
(base/"evidence/inputs/nemo-speaker-counting.json").write_text(json.dumps(report, indent=2)+"\n")
