# D · Main 3

Initial design. The current figure design is in [paired comparisons](paired_questions.md).

**Figure ID**

D · Main 3

**Research question**

With the true target direction supplied, how much does moving the interferer change extraction?

**One-sentence takeaway**

The mean target gain increases by about 5 dB between 15° and 120°.

**Dataset / sample size**

Six simulated rooms, eight angles per room, 48 fixed-target mixtures.

**Applicable baselines**

Local frozen PATSE, relative to microphone 0.

**Single primary metric**

Target scale-invariant signal-to-distortion ratio gain (dB).

**X-axis**

Actual target–interferer separation in degrees, on a linear physical scale.

**Y-axis**

Mean SI-SDR gain over microphone 0.

**Statistical unit**

Paired room; a bootstrap draw retains all eight angles.

**Expected plot type**

Single-column mean curve with room-clustered intervals and a zero reference.

**What this figure establishes**

Within this rendering protocol the interferer bearing changes target extraction quality.

**What remains unproven**

Real-meeting DOA estimation, universality of a threshold and geometry effects for other models.

**Relation to system design**

Condition the interpretation of a spatial intervention on the available target cue.
