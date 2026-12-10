"""Independent no-stemming ROUGE-L F1 for the released English NSF-QA references."""
from functools import lru_cache
import hashlib
import math
import re


@lru_cache(maxsize=2400)
def tokens(text):
    return re.findall('[a-z0-9]+',text.lower())


def f1(prediction,reference):
    a,b=tokens(prediction),tokens(reference)
    if not a or not b:
        return 0.
    last=[0]*(len(b)+1)
    for word in a:
        row=[0]
        for idx,other in enumerate(b):
            row.append(last[idx]+1 if word==other else max(row[-1],last[idx+1]))
        last=row
    return 2*last[-1]/(len(a)+len(b))


def verify_item(item, output_rows):
    """Check one stored summary against original answers in dataset order and all five references."""
    ordered = sorted(output_rows, key=lambda r: r[0])
    assert len(ordered) == 5
    assert [i for i, _, _ in ordered] == item['indices']
    answers = [answer for _, _, answer in ordered]
    assert item['answer_hashes'] == [hashlib.sha256(a.encode()).hexdigest() for a in answers]
    assert item['distinct_answers'] == len(set(answers))
    measured = [f1(answers[0], reference) for _, reference, _ in ordered]
    assert len(item['scores']) == 5
    assert all(math.isclose(a, b, rel_tol=0, abs_tol=1e-12) for a, b in zip(measured, item['scores']))
    assert math.isclose(item['best'], max(measured), rel_tol=0, abs_tol=1e-12)
    return max(measured)
