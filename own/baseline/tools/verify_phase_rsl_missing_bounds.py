"""Bound the effect of the duration of the released stereo RSL member on paired frame accuracy."""
import csv
from fractions import Fraction
import hashlib
import json
from math import ceil
from pathlib import Path

base = Path(__file__).resolve().parents[1]
inputs = base / 'evidence/inputs'


def accuracy_bounds(correct, total, added):
    assert 0 <= correct <= total and total > 0 and added >= 0
    return [Fraction(100 * n, total + added) for n in (correct, correct + added)]


def needed_errors(correct, total, upper):
    return max(0, ceil(100 * correct / upper - total))


def evaluate():
    assert accuracy_bounds(7, 8, 2) == [70, 90]
    assert needed_errors(7, 8, Fraction(70)) == 2
    assert needed_errors(7, 8, Fraction(90)) == 0
    inventory = json.loads((inputs / 'phase-rsl-complete-corpus-inventory.json').read_bytes())
    pair = inputs / 'phase-rsl-dev-independent.json'
    assert hashlib.sha256(pair.read_bytes()).hexdigest() == inventory['pair_receipt_sha256']
    paired = json.loads(pair.read_bytes())
    assert paired['primary']['modes'] == paired['repeat']['modes'] and paired['changed_probabilities'] == 0
    item, = inventory['input_unavailable']
    assert item['channels'] == 2 and inventory['decoded_in_each_environment'] + 1 == inventory['matched_speech_members']
    max_frames = 4 * item['samples'] // item['sample_rate']
    with (base / 'master_evaluation.csv').open() as stream:
        metric, = [r for r in csv.DictReader(stream) if r['model'] == 'phasecoder'
                   and r['dataset'] == 'RSL2019 dev' and r['metric'] == 'Acc10_percent'
                   and r['checkpoint_key'] == paired['primary_command']['source_commit']]
    target = Fraction(metric['published_score'])
    upper = target + Fraction(metric['allowed_tolerance'])
    rows = []
    for m in paired['primary']['modes']:
        total = m['speech_frames']
        correct = round(total * m['direction_given_speech_accuracy_percent'] / 100)
        assert abs(100 * correct / total - m['direction_given_speech_accuracy_percent']) < 1e-10
        low, high = accuracy_bounds(correct, total, max_frames)
        minimum = needed_errors(correct, total, upper)
        if minimum:
            assert accuracy_bounds(correct, total, minimum)[0] <= upper < accuracy_bounds(correct, total, minimum-1)[0]
        rows.append(dict(mode=m['mode'], active_frames=total, correct=correct,
                         accuracy_percent=100 * correct / total, minimum_percent=float(low), maximum_percent=float(high),
                         minimum_additional_all_wrong_frames_to_enter_tolerance=minimum))
    result = dict(condition_id=metric['condition_id'], published_accuracy_percent=float(target),
                  preregistered_tolerance_pp=float(upper-target), input=item, maximum_complete_250ms_frames=max_frames,
                  pair_sha256=inventory['pair_receipt_sha256'], modes=rows,
                  scope='Holds all available inputs, conditional direction estimates and WebRTC masks fixed. '
                        'Uses only the duration of the released stereo member. The original four-channel signal, '
                        'author scoring mask and original experiment roster are unknown.')
    dest = inputs / 'phase-rsl-stereo-coverage-bounds.json'
    pending = dest.with_suffix('.pending')
    pending.write_text(json.dumps(result, indent=2) + '\n')
    pending.replace(dest)
    print(max_frames, [r['minimum_additional_all_wrong_frames_to_enter_tolerance'] for r in rows])


if __name__ == '__main__':
    evaluate()
