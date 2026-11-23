# F · Supplement S1

Initial design. The current figure design is in [paired comparisons](paired_questions.md).

**Figure ID**

F · Supplement S1

**Research question**

What would access to a target microphone add to the recoverability ceiling?

**One-sentence takeaway**

Reference-guided selection recovers 17 of 32 missed turns from the array, rising to 29 when the target wearable is available.

**Dataset / sample size**

Four NOTSOFAR meetings, eight track misses sampled per meeting by a frozen hash rule.

**Applicable baselines**

Local MCA-DCF-DS and mic 0, plus the target wearable for diagnosis.

**Single primary metric**

Exact transcripts available under nested information sets, out of the same 32 misses.

**X-axis**

Exact transcripts (0 to 32).

**Y-axis**

Current path and nested reference-guided choices.

**Statistical unit**

Meeting, only four clusters; observed counts and descriptive bootstrap sensitivity.

**Expected plot type**

Single-column horizontal bars on a common denominator.

**What this figure establishes**

Additional signals enlarge the oracle candidate set under identical scoring.

**What remains unproven**

An online system can identify the winning output, or reproduce the gain without a wearable.

**Relation to system design**

Distinguish unavailable target audio from failure to choose among available streams.
