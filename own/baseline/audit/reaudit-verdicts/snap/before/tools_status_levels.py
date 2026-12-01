"""Four-level status of the 149 registered conditions, derived from master_evaluation.csv without changing it.

* functional: the official code and released weights produced every registered metric on the full split in the first environment;
* numerical: every registered metric is inside the registered tolerance (first environment, and the independent one when it exists);
* strict: the existing strict criterion (status PASS: official data, protocol, both environments);
* the model column `baseline_ready` is set by hand in READY below, following the rule that a model needs a strict pass on a
  representative official experiment of the configuration used in the research and no open mismatch that affects that configuration.

    python tools/status_levels.py
"""
import csv
from collections import Counter, OrderedDict, defaultdict
from pathlib import Path

base = Path(__file__).resolve().parents[1]
READY = {  # model -> (ready, basis)
    'community': (True, 'AMI SDM, AMI IHM and AISHELL-4 strict'),
    'diarizen': (True, 'AMI SDM, AliMeeting, MSDWild (both checkpoints), NOTSOFAR-1 strict'),
    'nemotron': (True, 'AliMeeting far and AMI MHM strict at all four latencies'),
    'dicow': (True, 'AMI IHM/SDM and LibriSpeechMix-1 strict; shares LibriSpeechMix 1- and 2-speaker oracle conditions with Dixtral under one scorer'),
    'lseend': (True, 'AMI eval and dev strict with the official test metric (headset mix, AMI checkpoint only)'),
    'dixtral': (False, 'LibriSpeechMix 1-, 2- and 3-speaker strict on the pinned PyTorch 2.10 stack, but the meeting condition AMI SDM is 19.685% against 19.4 in the first environment (+0.29, cause not identified); NOTSOFAR still running; QA scoring assets unpublished'),
    'moss': (False, 'released weights stop long English audio near 16.3k generated tokens; no official condition reproduced'),
    'spatex': (False, 'original 2 s evaluation scenes and the fixed-array checkpoint are unpublished'),
    'phasecoder': (False, 'evaluation recording list, speech mask and the 1.5M checkpoint are unpublished'),
    'arraydps': (False, 'full-split inference needs about 2,300 GPU-hours on this machine; SMS-WSJ needs licensed WSJ0'),
}


def main():
    rows = list(csv.DictReader((base/'master_evaluation.csv').open()))
    conditions = OrderedDict()
    for row in rows:
        conditions.setdefault(row['condition_id'], []).append(row)
    table, detail = defaultdict(Counter), []
    for cid, part in conditions.items():
        model = part[0]['model']
        has = lambda key: all(r[key] not in ('', None) for r in part)
        first, second = has('environment_a_score'), has('environment_b_score')
        inside_a = first and all(r['within_tolerance_a'] == 'True' for r in part)
        inside_b = second and all(r['within_tolerance_b'] == 'True' for r in part)
        strict = {r['status'] for r in part} == {'PASS'}
        numerical = inside_a and (inside_b or not second)
        level = 'STRICT' if strict else 'NUMERICAL' if numerical else 'FUNCTIONAL' if first else 'NOT_MEASURED'
        table[model].update(total=1, functional=first, numerical=numerical, strict=strict, both_environments=first and second)
        detail.append(dict(condition_id=cid, model=model, dataset=part[0]['dataset'], condition=part[0]['evaluation_condition'], level=level,
                           strict_status='+'.join(sorted({r['status'] for r in part})), first_environment_measured=first,
                           independent_environment_measured=second, inside_tolerance_first=inside_a, inside_tolerance_independent=inside_b))
    out = base/'evidence/status-levels.csv'
    with out.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(detail[0]))
        writer.writeheader()
        writer.writerows(detail)
    summary = base/'evidence/status-levels-by-model.csv'
    with summary.open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['model', 'conditions', 'functional', 'numerical', 'strict', 'strict_percent', 'baseline_ready', 'basis'])
        for model, c in table.items():
            writer.writerow([model, c['total'], c['functional'], c['numerical'], c['strict'], f"{100*c['strict']/c['total']:.1f}", *READY[model]])
            print(f"{model:11s} {c['total']:3d} functional {c['functional']:3d} numerical {c['numerical']:3d} strict {c['strict']:3d} ({100*c['strict']/c['total']:.1f}%) ready={READY[model][0]}")
    total = sum(c['strict'] for c in table.values())
    print('strict', total, '/', len(conditions), '| ready models', sum(v[0] for v in READY.values()))


if __name__ == '__main__':
    main()
