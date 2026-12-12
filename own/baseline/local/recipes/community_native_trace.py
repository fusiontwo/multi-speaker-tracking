"""Preserve the native unrounded annotation and per-file metric immediately after scoring."""
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

from pyannote.metrics.diarization import DiarizationErrorRate


def distinct_rttm_labels(annotation):
    labels = annotation.labels()
    if len(set(map(str, labels))) < len(labels):
        ordered = sorted(labels, key=lambda label: (type(label).__name__, str(label)))
        return annotation.rename_labels(mapping={label: f"SPEAKER_{i:02d}" for i, label in enumerate(ordered)})
    return annotation


def trace_native_scores(release, folder):
    folder.mkdir()
    assert release.DiarizationErrorRate is DiarizationErrorRate

    class RecordingMetric(DiarizationErrorRate):
        def __call__(self, reference, hypothesis, *args, **kwargs):
            result = super().__call__(reference, hypothesis, *args, **kwargs)
            uri, components = self.results_[-1]
            assert Path(uri).name == uri
            target = folder / (uri + ".json")
            assert not target.exists()
            segments = [[region.start, region.end, track, label]
                        for region, track, label in hypothesis.itertracks(yield_label=True)]
            record = dict(uri=uri, components=components, segments=segments)
            distinct = distinct_rttm_labels(hypothesis)
            if distinct is not hypothesis:
                export = folder / (uri + ".distinct-speakers.rttm")
                data = distinct.to_rttm().encode("utf-8")
                pending = export.with_suffix(".pending")
                pending.write_bytes(data)
                pending.replace(export)
                record["distinct_speaker_rttm"] = dict(file=export.name, sha256=hashlib.sha256(data).hexdigest())
            temp = target.with_suffix(".partial")
            temp.write_text(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
            temp.replace(target)
            return result

    return patch.object(release, "DiarizationErrorRate", RecordingMetric)
