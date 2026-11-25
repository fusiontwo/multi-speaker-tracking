from scripts.score_libriwasn_diarization import overlap_samples, scorer


def test_touching_and_single_sample_overlap(tmp_path):
    csv = tmp_path/"vad.csv"
    csv.write_text("A,0,5479936\nB,5479936,5480900\nC,5480899,5482000\n")
    assert overlap_samples(csv, 5482000) == ([[5480899, 5480900]], 2)


def test_overlap_only_scorer_excludes_other_recordings(tmp_path):
    active = ["SPEAKER overlap 1 0 1.0 <NA> <NA> A <NA> <NA>",
              "SPEAKER overlap 1 0 1.0 <NA> <NA> B <NA> <NA>"]
    silent = "SPEAKER elsewhere 1 0 5.0 <NA> <NA> C <NA> <NA>"
    rate = scorer(tmp_path, "overlap", [*active, silent], active[:1], ["overlap 1 0 0.0000625"], 2)
    assert rate["reference_speaker_samples"] == 2
    assert abs(rate["scored_speaker_seconds"] - 0.000125) < 1e-6
    assert "elsewhere" not in (tmp_path/"overlap.ref.rttm").read_text()
