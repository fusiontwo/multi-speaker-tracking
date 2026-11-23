"""Score genuine off-gate quiet intervals with the fixed verifier; do not pool with proposed candidates."""

import pandas as pd

from auxlib import MODES, OUT, read
from stream_io import beam_pair, raw_block
from verify_aux import predict


def main():
    recordings = read(OUT / "recordings.json")
    weights = read(OUT / "verifier.json")
    rows = []
    controls = pd.read_csv(OUT / "quiet_controls.csv")
    for case in controls[controls.label == "ARTIFACT"].itertuples(index=False):
        microphones = raw_block(recordings[case.session], case.block)
        streams, _ = beam_pair(microphones)
        outputs = predict(microphones, streams, weights)["policies"]
        for policy in MODES:
            rows.append(
                dict(
                    candidate=case.candidate,
                    split=case.split,
                    label=case.label,
                    aux_dbfs=case.aux_rms_dbfs,
                    policy=policy,
                    **outputs[policy],
                )
            )
    pd.DataFrame(rows).to_csv(OUT / "quiet_predictions.csv", index=False)


if __name__ == "__main__":
    main()
