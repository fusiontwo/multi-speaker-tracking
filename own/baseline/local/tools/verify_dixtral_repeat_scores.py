"""Measure the effect of repeated native summaries on five-reference ROUGE-L."""
from collections import defaultdict
import math

from rouge_score.rouge_scorer import RougeScorer

from dixtral_qa_native import read, summary_answers, write
from dixtral_qa_native_batch import base, root, roster, sha
from dixtral_rouge import f1


def read_answers(paired, role, directory, sequence):
    answers = defaultdict(list)
    for group in paired['groups']:
        folder = root / 'outputs' / directory / group['group']
        receipt = folder / 'completed.json'
        assert sha(receipt) == group[role]['completed_sha256']
        record = read(receipt)
        assert record['predictions_sha256'] == group[role]['predictions_sha256']
        for key, row in summary_answers(folder, record, sequence):
            answers[key].append(row)
    return {key: sorted(rows) for key, rows in answers.items()}


def main():
    evidence = base / 'evidence/inputs'
    paired_path = evidence / 'dixtral-native-qa-paired-900.json'
    paired = read(paired_path)
    assert paired['differing_questions'] == 0
    protocol, _, sequence = roster()
    answers = read_answers(paired, 'primary', 'dixtral-native-qa', sequence)
    assert answers == read_answers(paired, 'independent', 'dixtral-native-qa-independent', sequence)
    scorer = RougeScorer(['rougeL'], use_stemmer=False)
    items = []
    for (cut, speaker), rows in answers.items():
        if len(rows) != 5:
            continue
        assert len({index for index, _, _ in rows}) == 5
        scores = []
        for _, _, answer in rows:
            reference_scores = [scorer.score(reference, answer)['rougeL'].fmeasure for _, reference, _ in rows]
            for (_, reference, _), score in zip(rows, reference_scores, strict=True):
                assert math.isclose(score, f1(answer, reference), rel_tol=0, abs_tol=1e-12)
            scores.append(100 * max(reference_scores))
        items.append(dict(cut=cut, speaker=speaker, indices=[index for index, _, _ in rows],
                          distinct_answers=len({answer for _, _, answer in rows}), best_of_five_by_occurrence=scores,
                          spread_points=max(scores)-min(scores)))
    changed_text = [item for item in items if item['distinct_answers'] > 1]
    changed_score = [item for item in items if item['spread_points'] > 1e-10]
    assert items and changed_text and all(item['distinct_answers'] > 1 for item in changed_score)
    result = dict(scope='All groups with five native repeats in the fixed paired prefix. Each occurrence is evaluated against the same five references. No repeat is selected as the official prediction.',
                  native_questions=paired['questions'], paired_sha256=sha(paired_path), cutset_sha256=protocol['cutset_sha256'],
                  complete_prompts=len(items), changed_text=len(changed_text), changed_score=len(changed_score),
                  largest_prompt_spread_points=max(item['spread_points'] for item in items),
                  corpus_points_by_fixed_occurrence=[math.fsum(item['best_of_five_by_occurrence'][i] for item in items)/len(items)
                                                     for i in range(5)], prompts=items)
    write(evidence / 'dixtral-summary-repeat-score-sensitivity.json', result)
    print({k:v for k,v in result.items() if k not in ('scope','prompts','paired_sha256','cutset_sha256')})


if __name__ == '__main__':
    main()
