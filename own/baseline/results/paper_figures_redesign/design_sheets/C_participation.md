# C · Main 2

Initial design. The current figure design is in [paired comparisons](paired_questions.md).

**Figure ID**

C · Main 2

**Research question**

At comparable duration and overlap, which speakers lose more turns?

**One-sentence takeaway**

The least active speakers have more missed turns within the same meeting and acoustic timing bands.

**Dataset / sample size**

NOTSOFAR, common support for 9,734 turns across 772 matched cells from 93 meetings.

**Applicable baselines**

Community-1 and local MCA-DCF-DS.

**Single primary metric**

Bottom-minus-top speaking-time quartile difference in missed-turn rate (percentage points).

**X-axis**

Adjusted difference in percentage points; zero marks parity.

**Y-axis**

Diarization system.

**Statistical unit**

Meeting; resample all matched cells together.

**Expected plot type**

Single-column, two-row forest plot with horizontal 95% intervals.

**What this figure establishes**

Participation-associated differences persist under the specified matching.

**What remains unproven**

Distance, SNR, voice and within-band variation remain potential confounders.

**Relation to system design**

Report coverage by participation and protect low-participation speakers.
