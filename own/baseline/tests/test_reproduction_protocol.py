import pytest
from evaluation.rebuild.benchmark import select_sessions
from evaluation.rebuild.uma16 import score


def test_stage_pass_cannot_certify_a_model_without_full_protocol(tmp_path, monkeypatch):
    from scripts import verify_reproduction_release as release

    monkeypatch.setattr(release, "ROOT", tmp_path)
    receipt = tmp_path / "verified.json"
    receipt.write_text("{}")
    files = {"verified.json": release.digest(receipt)}
    gates = dict.fromkeys(("model_and_training", "complete_split_and_protocol", "representative_scores",
                           "independent_inference_and_environment", "code_config_weights_logs"), files)
    claim = {"paper_evidence_sha256": gates}
    with pytest.raises(ValueError, match="Unresolved"):
        release.full_paper_evidence("component", claim, False)
    with pytest.raises(ValueError, match="Unresolved"):
        release.full_paper_evidence("wrong-split", dict(claim, unresolved_paper_condition="excluded meetings"), True)
    with pytest.raises(ValueError, match="Missing full-paper"):
        release.full_paper_evidence("missing", {"paper_evidence_sha256": {"representative_scores": files}}, True)
    receipt.write_text("changed")
    with pytest.raises(ValueError, match="changed"):
        release.full_paper_evidence("changed", claim, True)


def test_lexical_floor_ignores_speaker_and_word_order(tmp_path):
    from scripts.reproduce_libricss_gss import independent_counts

    ref = tmp_path / "meeting.tsv"
    ref.write_text("speaker\tstart_time\ttranscription\na\t0\tONE TWO\nb\t1\tTHREE FOUR\n")
    hyp = [dict(speaker="x", start=0, text="FOUR THREE"), dict(speaker="y", start=1, text="TWO ONE")]
    assert independent_counts(ref, hyp) == (4, 4, 0)
    assert independent_counts(ref, [dict(speaker="x", start=0, text="ONE ONE")]) == (4, 3, 3)


def test_missing_session_in_all_inputs_is_incomplete():
    roster = {"sessions": ["a", "b"]}
    inputs = [{"a"}] * 3
    with pytest.raises(ValueError, match="Incomplete"):
        select_sessions(roster, *inputs)
    sessions, missing = select_sessions(roster, *inputs, allow_subset=True)
    assert sessions == ["a"]
    assert missing == {"reference": ["b"], "uem": ["b"], "prediction": ["b"]}


def test_empty_hypothesis_and_absent_meeting_are_distinct():
    ids, missing = select_sessions({"sessions": ["a"]}, {"a": []}, {"a"}, {"a"})
    assert ids == ["a"] and not any(missing.values())


def test_uma_missed_identity_and_overlap():
    ref = {
        "uem": [[0, 3]],
        "reference": [
            {"speaker": "X", "start": 0, "end": 2},
            {"speaker": "Y", "start": 1, "end": 3},
        ],
    }
    result = score(ref, [{"speaker": "cluster", "start": 0, "end": 2}])
    assert result["speakers"]["Y"]["zero_identified_segments"] == 1
    assert result["activity"]["DER"] == pytest.approx(0.5)


def test_register_live_meeting_and_preserve_pcm(tmp_path):
    import json
    import numpy as np
    import soundfile as sf
    from evaluation.rebuild.uma16 import register

    audio = tmp_path / "room.wav"
    pcm = np.arange(1600 * 16, dtype=np.int16).reshape(1600, 16)
    sf.write(audio, pcm, 16000, subtype="PCM_16")
    rttm = tmp_path / "gold.rttm"
    rttm.write_text("SPEAKER room 1 0 .1 <NA> <NA> s0 <NA> <NA>\n")
    words = tmp_path / "gold.jsonl"
    words.write_text(json.dumps(dict(speaker="s0", start=0, end=0.1, text="Hi")))
    dest = tmp_path / "registered"
    people = [f"s{i}" for i in range(8)]
    with pytest.raises(ValueError):
        register(audio, rttm, words, dest, people[:-1])
    assert not dest.exists()
    register(audio, rttm, words, dest, people)
    metadata = json.loads((dest / "room.json").read_text())
    assert metadata["speakers"] == people
    assert metadata["cohort"] == "co_present_natural_conversation"
    assert np.array_equal(sf.read(dest / "room.wav", dtype="int16")[0], pcm[:, 0])
    per = score(metadata, [])["speakers"]
    assert per["s0"]["zero_identified_utterances"] == 1
    assert per["s7"]["identity_recall"] is None


def test_asr_uses_the_registered_recording_and_runner_passes_single_ids():
    from evaluation.rebuild.uma16 import check_prediction_input
    from scripts.reproduce_suite import expand

    ref = {"session": "m1", "source_sha256": "all", "mono_sha256": "ch0"}
    assert "matched" in check_prediction_input(ref, {"source_sha256": "ch0"})
    with pytest.raises(ValueError, match="waveform"):
        check_prediction_input(ref, {"source_sha256": "other"})
    with pytest.raises(ValueError, match="session"):
        check_prediction_input(ref, {"session": "m2"})
    assert expand(["--participants", "args:ids"], {"ids": ["A B", "C"]}) == [
        "--participants",
        "A B",
        "C",
    ]
    with pytest.raises(ValueError):
        expand(["args:ids"], {"ids": "A B C"})


def test_sms_split_is_checked_independently_of_supplied_waveforms(
    tmp_path, monkeypatch
):
    import json
    import os
    import numpy as np
    import soundfile as sf
    from evaluation.rebuild import sms_wsj

    # Reduce the fixed registry size only for this filesystem fixture.
    monkeypatch.setattr(sms_wsj, "SIZE", 2)
    records = {}
    dirs = {
        kind: tmp_path / kind / sms_wsj.SPLIT
        for kind in ("observation", "early", "tail")
    }
    for folder in dirs.values():
        folder.mkdir(parents=True)
    base = tmp_path / "fixture.wav"
    sf.write(base, np.zeros((80, 6)), 8000)
    for room in range(2):
        sid = f"{room}_a_b"
        records[sid] = dict(
            example_id=sid,
            num_speakers=2,
            speaker_id=["a", "b"],
            audio_path={"observation": f"official/{sid}.wav"},
            num_samples={"observation": 80},
        )
        for folder, suffixes in (
            ("observation", [""]),
            ("early", ["_0", "_1"]),
            ("tail", ["_0", "_1"]),
        ):
            for suffix in suffixes:
                os.link(base, dirs[folder] / (sid + suffix + ".wav"))
    database = tmp_path / "database.json"
    database.write_text(json.dumps({"datasets": {sms_wsj.SPLIT: records}}))
    out = tmp_path / "registered"
    sms_wsj.prepare(database, tmp_path, out)
    assert {r["session"] for r in sms_wsj.registered(out)} == set(records)
    (dirs["observation"] / "0_a_b.wav").unlink()
    with pytest.raises(ValueError, match="missing 1"):
        sms_wsj.prepare(database, tmp_path, tmp_path / "incomplete")
    bad = records.pop("0_a_b")
    bad["example_id"] = "1_c_d"
    records["1_c_d"] = bad
    database.write_text(json.dumps({"datasets": {sms_wsj.SPLIT: records}}))
    with pytest.raises(ValueError, match="room index"):
        sms_wsj.inventory(database)


def test_source_fetch_pins_commit_and_refuses_modified_checkout(tmp_path):
    from scripts.reproduction_assets import fetch_sources
    import subprocess

    repo = tmp_path / "origin"
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    (repo / "script.py").write_text("version = 1\n")
    subprocess.run(["git", "-C", repo, "add", "script.py"], check=True)
    subprocess.run(
        [
            "git",
            "-C",
            repo,
            "-c",
            "user.name=test",
            "-c",
            "user.email=test@example.invalid",
            "commit",
            "-qm",
            "v1",
        ],
        check=True,
    )
    sha = subprocess.check_output(
        ["git", "-C", repo, "rev-parse", "HEAD"], text=True
    ).strip()
    dest = tmp_path / "vendor"
    pins = {"tiny": {"url": str(repo), "commit": sha}}
    fetch_sources(pins, dest)
    fetch_sources(pins, dest)
    (dest / "tiny/script.py").write_text("version = 2\n")
    with pytest.raises(ValueError, match="Local changes"):
        fetch_sources(pins, dest)


def test_uma_suite_requires_the_live_registration_and_covers_sixteen(tmp_path):
    import json
    from scripts.uma16_benchmark import validate_inputs, ROOT

    registry = json.loads((ROOT / "configs/uma16_tasks.json").read_text())
    recipes = json.loads((ROOT / "configs/reproduction_recipes.json").read_text())
    assert len(registry) == 16
    for spec in registry.values():
        assert spec["recipe"] in recipes
    ref = tmp_path / "replay.json"
    ref.write_text(json.dumps({"session": "playback"}))
    with pytest.raises(ValueError, match="co-present"):
        validate_inputs(tmp_path / "unused.wav", ref, False)


def test_qa_cutset_rejects_same_length_substituted_device(tmp_path, monkeypatch):
    import gzip
    import json
    from evaluation.rebuild import dixtral_summaries as summaries

    roster = tmp_path / "registered.json"
    roster.write_text(
        json.dumps(
            {
                "records": {
                    "S1": {
                        "meeting": "MTG_1",
                        "device": "sc_0",
                        "frames": 80,
                        "audio_sha256": "test",
                    }
                }
            }
        )
    )
    monkeypatch.setattr(summaries, "NSF_ROSTER", roster)
    monkeypatch.setattr(summaries, "COUNT", 1)
    cuts = tmp_path / "cuts.jsonl.gz"

    def write(sid):
        with gzip.open(cuts, "wt") as stream:
            stream.write(
                json.dumps({"recording": {"id": sid, "num_samples": 80}}) + "\n"
            )

    write("sdm_MTG_1_sc_0")
    assert len(summaries.read_cuts(cuts)) == 1
    write("sdm_MTG_other_sc_0")
    with pytest.raises(ValueError, match="device IDs"):
        summaries.read_cuts(cuts)


def test_published_display_precision_uses_decimal_half_up():
    from scripts.verify_reproduction_release import displayed

    assert displayed(0.375, "0.38")
    assert displayed(18.578025, "18.6")
    assert not displayed(11.1231, "11.14")


def test_default_comparison_ledger_matches_recomputed_evidence(tmp_path, monkeypatch):
    import json
    import sys
    from scripts import verify_reproduction_release as release

    fresh = tmp_path / "grades.json"
    monkeypatch.setattr(sys, "argv", ["verify_reproduction_release", str(fresh)])
    release.main()
    published = json.loads((release.EVIDENCE / "grades.json").read_text())
    assert published == json.loads(fresh.read_text())
    assert set(published["eligible_paper_baselines"]) == {
        model for model, row in published["Track_A"].items() if row["grade"] == "PAPER_REPRODUCED"
    }


@pytest.mark.parametrize(
    "reason", ["zero-size array reduction", "negative dimensions are not allowed"]
)
def test_gss_undefined_pause_split_uses_native_decoder_on_the_whole_wave(
    monkeypatch, reason
):
    import sys
    from pathlib import Path
    from types import SimpleNamespace

    import numpy as np

    from evaluation.rebuild.libricss_gss_asr import recognize_segment

    wave = np.zeros(192001, dtype=np.float32)
    wave[:3] = 1
    pb = SimpleNamespace(io=SimpleNamespace(load_audio=lambda path: wave))
    monkeypatch.setitem(sys.modules, "paderbox", pb)

    def fails_on_empty_energy(path):
        raise ValueError(reason)

    def decode(samples):
        assert samples is wave
        return [("native transcript",)]

    recognizer = SimpleNamespace(apply_asr=fails_on_empty_energy, speech2text=decode)
    text, handling = recognize_segment(recognizer, Path("segment.wav"))
    assert text == "native transcript"
    assert handling["samples_above_upstream_threshold"] == 3
    wave[:1024] = 1
    with pytest.raises(ValueError, match=reason):
        recognize_segment(recognizer, Path("segment.wav"))


def test_ramc_training_audio_is_lossless_and_validates_existing_flac(tmp_path):
    import hashlib
    import numpy as np
    import soundfile as sf
    from scripts.prepare_magicdata_test import lossless_training_wave

    samples = np.array([-32768, -1, 0, 1, 32767], dtype="<i2")
    original, compressed = tmp_path / "source.wav", tmp_path / "train.flac"
    sf.write(original, samples, 16000, subtype="PCM_16")
    pcm_hash = hashlib.sha256(samples.tobytes()).hexdigest()
    assert lossless_training_wave(original, compressed) == pcm_hash
    assert lossless_training_wave(original, compressed) == pcm_hash
    sf.write(compressed, samples[::-1], 16000, subtype="PCM_16")
    with pytest.raises(ValueError, match="Different decoded"):
        lossless_training_wave(original, compressed)
