"""Matched sensitivity to ASR and recursively predicted speaker history."""

import pandas as pd
from language import RESULTS, rows
from score import estimate, frame


def main():
    target = pd.DataFrame(rows("targets")).merge(pd.DataFrame(rows("scoring_key")), on="uid")
    target = target[target.role.isin(["dev", "test"])].set_index("uid")
    conditions = [(text, history) for text in ("ref", "asr") for history in ("oracle", "predicted")]
    for text, history in conditions:
        name = f"{text}_{history}"
        data = frame(RESULTS / f"language-tuned4b-{text}-{history}.jsonl")
        pred = data[data.target & (data.condition == "ordered10")].set_index("uid").pred
        if not pred.index.is_unique or set(pred.index) != set(target.index):
            raise ValueError(f"Incomplete paired output for {name}")
        target[name] = (pred.loc[target.index] != target.speaker).astype(int)
    results = []
    for split, data in target.groupby("role"):
        for cohort, g in [("all_transcripts", data), ("single", data[data.active.map(len) == 1])]:
            for text, history in conditions:
                key = f"{text}_{history}"
                for measure, values in [
                    ("error_percent", g[key]),
                    ("change_from_ref_oracle_pp", g[key] - g.ref_oracle),
                ]:
                    results.append(
                        dict(
                            split=split,
                            cohort=cohort,
                            transcript=text,
                            history=history,
                            measure=measure,
                            **estimate(g, 100 * values, "meeting"),
                        )
                    )
    pd.DataFrame(results).to_csv(RESULTS / "language-asr-history.csv", index=False)


if __name__ == "__main__":
    main()
