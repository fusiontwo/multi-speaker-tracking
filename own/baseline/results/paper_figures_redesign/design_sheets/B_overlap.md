# B · Main 1

Initial design. The current figure design is in [paired comparisons](paired_questions.md).

**Figure ID**

B · Main 1

**Research question**

How does missing a given speaker’s turn vary with its overlap fraction?

**One-sentence takeaway**

Both tested diarizers miss most turns in the highest overlap band.

**Dataset / sample size**

NOTSOFAR, all 22,117 reference turns in 93 shared meetings.

**Applicable baselines**

Community-1 and the local MCA-DCF-DS activity branch.

**Single primary metric**

Fraction of reference turns with under 50% coverage by the mapped speaker track.

**X-axis**

Percentage of reference-turn time occupied by another speaker, four fixed bands.

**Y-axis**

Missed turns (%), full 0–100 scale.

**Statistical unit**

Meeting; joint cluster bootstrap across bands and systems.

**Expected plot type**

Single-column line plot with interval whiskers.

**What this figure establishes**

Association of overlap with time coverage of a particular speaker.

**What remains unproven**

Overlap alone may not cause the observed deficit; missed turns do not count distinct missing people.

**Relation to system design**

Evaluate occupied time explicitly when searching for missed speech.
