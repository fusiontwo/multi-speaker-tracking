"""Check author import interfaces on a generated native Orbax and stored 250 ms decisions."""

import argparse
import csv
import json
from pathlib import Path
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase_author_small import export, R
from phase_author_windows import native, join
from flax import nnx
import orbax.checkpoint as ocp


def verify(directory):
    outcomes = {}
    for name in ("rsl-dev", "rsl-test", "task12", "task3"):
        known = {}
        for key, angle in native(name):
            known.setdefault(angle is None, (key, angle))
            if len(known) == 2:
                break
        assert len(known) == 2
        roster = directory / (name + ".csv")
        output = directory / (name + "-out.csv")
        with roster.open("w") as f:
            writer = csv.writer(f)
            writer.writerow(["recording", "frame_start_ms", "author_weight"])
            writer.writerows((*key, 0.75) for key, _ in known.values())
        join(name, roster, output)
        with output.open() as f:
            for row, (key, angle) in zip(
                csv.DictReader(f), known.values(), strict=True
            ):
                assert (row["recording"], int(row["frame_start_ms"])) == key
                assert float(row["author_weight"]) == 0.75
                assert bool(int(row["native_no_source"])) == (angle is None)
                assert (
                    float(row["native_azimuth_deg"])
                    if row["native_azimuth_deg"]
                    else None
                ) == angle
        outcomes[name] = "exact-key speech and no-source decisions"
    for i, csv_content in enumerate(("missing,0\n", "duplicate,0\nduplicate,0\n")):
        roster = directory / f"bad-{i}.csv"
        roster.write_text("recording,frame_start_ms\n" + csv_content)
        try:
            join("task3", roster, directory / "invalid-output")
        except ValueError:
            assert not (directory / "invalid-output").exists()
        else:
            raise AssertionError("Invalid roster accepted")
    _, graph, weights, rest, _ = R.build(R.SMALL)
    path = directory / "orbax"
    config = directory / "config.json"
    config.write_text(json.dumps(R.SMALL))
    with ocp.StandardCheckpointer() as ck:
        ck.save(path, nnx.state(nnx.merge(graph, weights, rest)))
        ck.wait_until_finished()
    export(path, config, directory / "export")
    data = json.loads((directory / "export/receipt.json").read_text())
    return dict(
        synthetic_orbax=True,
        parameters=data["parameters"],
        max_abs=data["native_max_abs"],
        source_revision=data["source_revision"],
        windows=outcomes,
        invalid_rosters_rejected=2,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    with tempfile.TemporaryDirectory() as temp:
        result = verify(Path(temp))
    a.output.write_text(json.dumps(result, indent=2) + "\n")
