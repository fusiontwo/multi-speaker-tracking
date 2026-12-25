from itertools import groupby


def blocks(rows, key):
    start = 0
    for label, items in groupby(rows, key=lambda q: q[key]):
        group = list(items)
        yield start, start + len(group), label, " ".join(q["word"] for q in group)
        start += len(group)
