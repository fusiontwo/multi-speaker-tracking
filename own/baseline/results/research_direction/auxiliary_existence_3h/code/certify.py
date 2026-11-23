"""Do not call a mixed-source output leakage merely because its leading source matches the primary."""

import pandas as pd
from auxlib import OUT


def certification(d):
    d = d.copy()
    # Earlier extraction tables retained a signed numerator when every held-out
    # unique power was nonpositive. Those outputs cannot pass the ownership gate.
    for column in ["primary_source_share", "aux_source_share"]:
        if column in d:
            d[column] = d[column].clip(lower=0)
    d["leading_owner_label"] = d.label
    leak = (d.label == "LEAKAGE") & (d.plausible_reference_sources > 1)
    auxiliary_runner = (d.aux_unique - d.aux_margin).clip(lower=0)
    ambiguous = leak & ((d.aux_source_share < 0.85) | (auxiliary_runner > 0.08))
    d.loc[ambiguous, "label"] = "UNVERIFIABLE"
    d.loc[ambiguous, "reason"] = "same leading source with non-negligible competing reference evidence"
    return d


def main():
    p = OUT / "labels.csv"
    d = pd.read_csv(p)
    if "leading_owner_label" in d:
        # Regenerate from the fresh extraction stage, or retain an already certified table.
        return
    d = certification(d)
    im = pd.read_csv(OUT / "image_witness.csv").set_index("id")
    d["image_witness"] = d.id.map(im.image_label).fillna("UNVERIFIABLE")
    disagree = (
        (d.image_witness != "UNVERIFIABLE")
        & d.label.isin(["DISTINCT", "LEAKAGE"])
        & (d.image_witness != d.label)
    )
    d.loc[disagree, "label"] = "UNVERIFIABLE"
    d.loc[disagree, "reason"] = "independent room-image reconstruction contradicts ownership"
    d.to_csv(p, index=False)


if __name__ == "__main__":
    main()
