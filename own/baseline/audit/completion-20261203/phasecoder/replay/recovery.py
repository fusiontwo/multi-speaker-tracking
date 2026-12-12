"""Commit and verify replay checkpoints and their native transition witnesses."""
import hashlib
import json
import os


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def sync_directory(path):
    fd = os.open(path, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def event_manifests(root, events, step, verify=False):
    if not set(events) <= {"first_constant", "first_plus50"}:
        raise ValueError("Unrecognized transition type")
    result = {}
    for name in set(events.values()):
        path = root / name / "event.json"
        data = json.loads(path.read_bytes())
        if not 0 < data["step"] <= step or data["exact_native_model_and_adam_replay"] is not True:
            raise ValueError("Invalid transition witness")
        if name == events.get("first_plus50") and data["direction_class"] != 23:
            raise ValueError("Wrong class in +50 degree witness")
        if verify and not all(file_hash(path.parent / key) == value for key, value in data["files"].items()):
            raise ValueError("Transition payload changed")
        result[name] = file_hash(path)
    return result


def save(root, attempt, release, binding, k, params, optimizer, rng, geometry, history, events, pending_losses=()):
    state = attempt / f"resume-{k}.npz"
    release.tree_save(state, (params, optimizer))
    receipt = dict(step=k, state=str(state.relative_to(root)), sha256=file_hash(state), binding=binding,
                   samples=rng.bit_generator.state, geometry=geometry.bit_generator.state, history=history,
                   events=dict(events), event_manifests=event_manifests(root, events, k))
    if pending_losses:
        receipt["pending_losses"] = list(pending_losses)
    release.write_json(root / "cursor.json", receipt)


def checked_cursor(root, binding):
    path = root / "cursor.json"
    receipt = json.loads(path.read_bytes())
    state = root / receipt["state"]
    assert receipt["binding"] == binding and file_hash(state) == receipt["sha256"]
    k = receipt["step"]
    assert k > 0 and receipt["history"][-1]["step"] == k - k % 1000
    assert len(receipt.get("pending_losses", [])) == k % 1000
    manifests = event_manifests(root, receipt["events"], k, verify=True)
    if manifests != receipt["event_manifests"]:
        raise ValueError("Committed event manifest changed")
    return receipt


def publish_terminal(root, release, binding):
    receipt = checked_cursor(root, binding)
    assert receipt["step"] == 16000
    assert [row["step"] for row in receipt["history"]] == list(range(0, 16001, 1000))
    events = receipt["events"]
    found = set(events) == {"first_constant", "first_plus50"}
    status = "both transitions localized" if found else "registered replay ended with missing exact transition"
    done = dict(step=16000, events=events, original_sha256=binding["recipe"], status=status, binding=binding,
                cursor_sha256=file_hash(root / "cursor.json"), event_manifests=receipt["event_manifests"])
    if binding.get("controlled_on_divergence"):
        differences = [row["step"] for row in receipt["history"] if row["historical_comparison"]]
        done["first_historical_difference"] = differences[0] if differences else None
        done["historical_metrics_matched"] = not differences
        if differences:
            done["status"] = "independent controlled trajectory; historical metrics differ"
    output = root / "complete.json"
    pointer = root / "first-events.json"
    if output.exists():
        assert json.loads(output.read_bytes()) == done and json.loads(pointer.read_bytes()) == events
        return
    release.write_json(pointer, events)
    release.write_json(output, done)


def load(root, release, binding, params, optimizer, rng, geometry):
    if not (root / "cursor.json").exists():
        return -1, params, optimizer, [], {}
    receipt = checked_cursor(root, binding)
    params, optimizer = release.tree_load(root / receipt["state"], (params, optimizer))
    rng.bit_generator.state = receipt["samples"]
    geometry.bit_generator.state = receipt["geometry"]
    return receipt["step"], params, optimizer, receipt["history"], receipt["events"]
