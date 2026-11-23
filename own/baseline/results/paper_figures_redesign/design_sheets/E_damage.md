# E · Main 4

Initial design. The current figure design is in [paired comparisons](paired_questions.md).

**Figure ID**

E · Main 4

**Research question**

When an audio front end replaces the original microphone, which exact transcripts change?

**One-sentence takeaway**

Every waveform path damages some correct transcripts; the local MCA path also recovers ten.

**Dataset / sample size**

NOTSOFAR, 61 turns in 18 registered four-second clips, with six initially exact turns and 55 initially incorrect.

**Applicable baselines**

Mic 0 as paired reference; SpatialNet, local MCA-DCF-DS, fixed-bearing PATSE and oracle-count ArrayDPS.

**Single primary metric**

Number of exact-transcript transitions in the identical cohort, separated by direction.

**X-axis**

Signed counts; loss to the left, recovery to the right, both measured from zero.

**Y-axis**

Waveform front end used by the common recognizer.

**Statistical unit**

Paired turn; meeting-level intervals on transition incidence in the accompanying table.

**Expected plot type**

Single-column diverging bars.

**What this figure establishes**

Different utterances can improve and deteriorate when a front end changes.

**What remains unproven**

Persistent identity, effects on unseen meetings and audio-only causes of ASR edits.

**Relation to system design**

Charge existing correct speech lost alongside newly recovered speech.
