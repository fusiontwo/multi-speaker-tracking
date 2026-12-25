"""Independent offline check of the causal word vote."""

import numpy as np


def timed_words(words, scores):
    # The 10 ms grid position fully determines the original 400 ms causal vote.
    result = []
    for w in words:
        frame = round(float(w["emit_grid_s"]) * 100)
        end = max(1, frame - 40)
        part = scores[max(0, end - 24) : end]
        v = (part * (part >= 0.5)).sum(0)
        result.append("S" + str(v.argmax() + 1) if v.max() > 0 else "UNK")
    return result
