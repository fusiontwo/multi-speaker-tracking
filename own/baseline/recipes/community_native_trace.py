"""Preserve the native unrounded annotation and per-file metric immediately after scoring."""
import json
from pathlib import Path
from unittest.mock import patch

from pyannote.metrics.diarization import DiarizationErrorRate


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
            temp = target.with_suffix(".partial")
            temp.write_text(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
            temp.replace(target)
            return result

    return patch.object(release, "DiarizationErrorRate", RecordingMetric)
