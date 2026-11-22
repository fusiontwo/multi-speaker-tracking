"""Estimate the remaining five-epoch adaptation cost from native, per-recording work."""
import json
from pathlib import Path

from evaluation.io import digest
from scripts.serial_experiments import save


M=Path('results/metrics')
OUT=M/'mca_five_epoch_local_teacher'


def main():
    rows=[]
    for split,n in [('dev',6),('test',54)]:
        inventory=sorted((M/'mca_session_enrolled_features'/split).glob('[0-9][0-9][0-9]/summary.json'))
        if len(inventory)!=n:raise ValueError('Incomplete recording-specific feature inventory')
        epochs=OUT/split/'000/training_epochs.json'
        native=OUT/split/'000/complete.json'
        measured=json.loads(epochs.read_text())
        manifest=json.loads(native.read_text())
        if digest(epochs)!=manifest['files'][epochs.name] or len(measured)!=5:
            raise ValueError('Expected five authenticated native training epochs')
        exposures=sum(x['examples'] for x in measured)
        wall=sum(x['seconds'] for x in measured)
        visits={p.parent.name:5*json.loads(p.read_text())['training_windows'] for p in inventory}
        if visits['000']!=exposures:raise ValueError('Recorded and planned native training inputs differ')
        rows.append(dict(split=split,recordings=n,first_recording_examples=exposures,first_recording_loop_s=wall,
            additional_recordings=n-1,additional_examples=sum(visits.values())-exposures,
            projected_additional_loop_s=(sum(visits.values())-exposures)*wall/exposures,
            examples_per_recording=visits,feature_inventory_sha256={p.parent.name:digest(p) for p in inventory},
            original_epoch_sha256=digest(epochs),native_sha256=digest(native)))
    save(OUT/'cohort_cost_at_first_recording.json',dict(rows=rows,code_sha256=digest(__file__),
        scope='Budget estimate frozen at one completed recording per split. Each target independently starts from the same '
              'student and uses 5 complete epochs with the same local teacher. Counts are exact train-window visits. '
              'Projected time applies that split’s observed seconds per example and excludes GPU queues, initial model '
              'loading, cache misses, post-training inference and scoring. This budget describes supplementary '
              'local-teacher transfer and does not estimate original 1,700-hour training or authors’ elapsed time.'))


if __name__=='__main__':
    main()
