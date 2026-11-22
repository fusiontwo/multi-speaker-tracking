"""Check the published local reports, turn-level audit, and the two training-path receipts."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from evaluation.io import digest
from scripts.serial_experiments import save


def read(path):
    return json.loads(Path(path).read_text())


def check_hashes(hashes, root=Path(".")):
    for name, expected in hashes.items():
        if digest(root/name) != expected:
            raise ValueError(f"Evidence changed: {root/name}")


def main():
    published = Path("results/observations")
    audit = Path("results/recovery_oracle/notsofar_sc_array/reaudit")
    logs = Path("results/logs")
    closure = read(published/"local_closeout.json")
    seal = read(logs/"local_scope_complete.json")
    check_hashes({str(published/"local_closeout.json"): seal["local_closeout_sha256"]})
    check_hashes(closure["sources"])
    for name, entry in closure["reports"].items():
        check_hashes({f"{name}.pdf":entry["pdf_sha256"],f"{name}.md":entry["md_sha256"]},published)
    models = pd.read_csv("results/tables/local_model_readiness.csv")
    assert len(models) == models.model.nunique() == 7
    for row in models.itertuples():
        check_hashes(json.loads(row.evidence_sha256))
    for figure in read(published/"local_figure_index.json"):
        check_hashes(figure["hashes"])
    findings = read(published/"local_observations.json")
    for card in findings:
        check_hashes(card["support_sha256"])
    data = read(audit/"summary.json")
    check_hashes(data["tables_sha256"],audit)
    turns = pd.read_csv(audit/"turns.csv.gz", float_precision="round_trip")
    assert not turns.duplicated(["session","utterance_id"]).any()
    assert np.all(turns[["initial_miss","middle","initial_covered"]].sum(axis=1) == 1)
    assert len(turns) == 19331 and turns.session.nunique() == 80
    gains = []
    clocks = []
    for action in data["actions"]:
        name = action["action"]
        flag = turns.initial_miss & (turns[name]>=.5)
        hurt = turns.initial_covered & (turns[name]<.5)
        assert np.array_equal(flag,turns[name+"_gain"]) and np.array_equal(hurt,turns[name+"_damage"])
        assert flag.sum()-hurt.sum() == action["severe_recovery_minus_damage"]
        assert (turns[name]>=.5).sum()-turns.initial_covered.sum() == action["net_all_covered"]
        gains.append(flag)
        clocks.append(turns[name+"_clock_gain"])
    votes = np.sum(gains,axis=0)
    assert (votes>0).sum() == data["oracle"] and (votes>=2).sum() == data["recovered_by_two_or_more"]
    assert max(map(np.sum,gains)) == data["best_fixed"]
    assert np.any(clocks,axis=0).sum() == data["exact_clock_oracle"]
    roundtrip = logs/"phasecoder_supervised_roundtrip.log"
    receipt = json.loads(roundtrip.read_text().splitlines()[-1])
    assert receipt["reloaded_heads_and_embedding_bitwise_equal"] and not receipt["performance_evaluation"]
    assert read(logs/"serial_experiments/state.json")["status"] == "completed_registered_queue"
    files=[roundtrip, logs/"arraydps_official_training_config.log", logs/"serial_experiments/local_scope_oracle_reaudit.json",
           logs/"local_scope_complete.json",published/"local_native_score_validation.json",Path(__file__)]
    save(logs/"local_delivery_validation.json",dict(
        models=len(models),local_cells=closure["dataset_model_cells"],findings=len(findings),figures=closure["selected_figures"],
        audit_turn_keys=len(turns),turn_counting_policy="Frozen CSV thresholds; exact native clock companion retained",
        oracle=data["oracle"],best_fixed=data["best_fixed"],best_gross_fixed_damage=max(data["actions"],key=lambda x:x["recovered"])["damage"],
        exact_clock_oracle=data["exact_clock_oracle"],exact_clock_best_fixed=data["exact_clock_best_fixed"],
        sources={str(p):digest(p) for p in files}))


if __name__ == "__main__":
    main()
