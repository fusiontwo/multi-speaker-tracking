"""Replay the archived clustering inputs and isolate the August label conversion."""
from pathlib import Path
import hashlib
import json
import os

import numpy as np
import torch
from pyannote.audio import Pipeline
from pyannote.audio.core.task import Problem, Resolution, Specifications
from pyannote.core import SlidingWindow, SlidingWindowFeature
from pyannote.database.util import load_rttm, load_uem
from pyannote.metrics.diarization import DiarizationErrorRate
from scipy.optimize import linear_sum_assignment

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ART = (ROOT / '.artifacts').resolve()
FOLDER = ART / 'outputs/community-published-msdwild-20261203/vbx'
PROTOCOL = ART / 'outputs/community-benchmark-msdwild/protocol'


def digest(data):
    return hashlib.sha256(data).hexdigest()


def load(folder, name):
    with np.load(folder / (name + '.npz')) as archive:
        return archive['data']


def compare_speakers(a, b):
    width = max(a.shape[1], b.shape[1])
    a, b = [np.pad(x, ((0, 0), (0, width - x.shape[1]))) for x in (a, b)]
    cost = (a[:, :, None] != b[:, None, :]).sum(axis=0)
    i, j = linear_sum_assignment(cost)
    return int(np.any(a[:, i] != b[:, j], axis=1).sum())


def main():
    assert os.environ['CUDA_VISIBLE_DEVICES'] == ''
    torch.set_num_threads(2)
    with torch.serialization.safe_globals([Problem, Resolution, Specifications]):
        model = Pipeline.from_pretrained(ART / 'models/community')
    stages = json.loads((HERE / 'cluster-panel.json').read_text())['panel']
    scope = load_uem(str(PROTOCOL / 'test.uem'))
    metric = DiarizationErrorRate(collar=0, skip_overlap=False)
    rows = {}
    for uid, observed in stages.items():
        runs = {s: next((FOLDER / f'{uid}-{s}-0').glob('*/recordings.json')).parent
                for s in ('release', 'august')}
        window = SlidingWindow(duration=model._segmentation.duration, step=model._segmentation.step)
        seg = SlidingWindowFeature(load(runs['release'], 'segmentation'), window)
        count = model.speaker_count(seg, model._segmentation.model.receptive_field, warm_up=(0., 0.))
        assert np.array_equal(count.data, load(runs['release'], 'speaker_counting'))
        count.data = count.data.astype(np.int8)
        hard, _, _ = model.clustering(embeddings=load(runs['release'], 'embeddings'),
                                      segmentations=seg, min_clusters=1, max_clusters=np.inf)
        converted = np.unique(hard, return_inverse=True)[1].reshape(hard.shape)
        inactive = seg.data.sum(1) == 0
        ref = load_rttm(str(PROTOCOL / 'truth' / (uid + '.rttm')))[uid]
        predictions = {}
        components = {}
        for side, assignment in [('release', hard), ('august', converted)]:
            assert digest(assignment.tobytes()) == observed[side]['hard_sha256']
            masked = np.where(inactive, -2, assignment)
            discrete = model.reconstruct(seg, masked, count)
            assert np.array_equal(discrete.data, load(runs[side], 'discrete_diarization'))
            predictions[side] = discrete.data
            hyp = model.to_annotation(discrete, min_duration_on=0., min_duration_off=model.segmentation.min_duration_off)
            components[side] = metric.compute_components(ref, hyp, uem=scope[uid])
        rows[uid] = dict(active_unassigned=int(((hard == -2) & ~inactive).sum()),
                         frames=len(count.data), different_frames_after_global_mapping=compare_speakers(*predictions.values()),
                         components=components, DER={s: 100 * metric.compute_metric(c) for s,c in components.items()})
    dest = HERE / 'assignment.json'
    tmp = dest.with_suffix('.pending')
    tmp.write_text(json.dumps(dict(registration=digest((HERE / 'assignment-registration.md').read_bytes()),
                                   driver=digest(Path(__file__).read_bytes()), rows=rows), indent=1) + '\n')
    tmp.replace(dest)
    print(rows, flush=True)


if __name__ == '__main__':
    main()
