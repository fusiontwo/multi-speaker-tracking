#!/usr/bin/env python3
"""Writes research_baseline/deep-search-20261201/phasecoder.json (PhaseCoder strict search, 2026-12-01).

Pure data: every value below was read from the cited file/API response during the search; nothing is
computed from model outputs. Run: python3 -I build_record.py <out.json>
"""
import json
import sys

S = "/tmp/claude-1000/-home-yereum-proj-multi-speaker-own-baseline/f7a08ee9-d7c2-4f24-b54b-2955bbb26a0b/scratchpad/deep1201/phasecoder"
PKG = "/home/yereum/proj/multi-speaker/own/baseline"

record = {
    "model": "phasecoder",
    "date": "2026-12-01",
    "agent_scope": (
        "Read-only public/official search, 2026-12-01 KST. CPU only, no model inference, no LOCATA/RSL audio "
        "processed, nothing posted, no login, no challenge page bypassed. Downloads only under " + S + ". "
        "Written: this file and audit/phasecoder-strict-search-20261201/{grid_and_frames_check.py,build_record.py}. "
        "No commit. Read first and not repeated: research_baseline/deep-search-20261130/phasecoder.json (F1-F14), "
        "evidence/inputs/phasecoder-research-20261130.json scale_search (S1-S13), every PhaseCoder section of PROTOCOL.md, "
        "the 14 PhaseCoder rows (7 conditions) of master_evaluation.csv, research_baseline/AUTHOR_REQUESTS.md items 1-9."
    ),
    "fact_vs_inference": "Every field is FACT (quoted text, API response, git object or measured hash) unless it says INFERENCE.",
    "parts": {
        "A": "public 6M spatial encoder (checkpoints/v1, phasecoder_jax, colab)",
        "B": "1.5M 'Small' encoder (paper Table 1 / Appendix model configurations)",
        "C": "Gemma-3n-E4B-it spatial audio LLM: LoRA, spatial projector, BSA/ESA tokens, prompts, QA data, targeted transcription",
    },
}

# ----------------------------------------------------------------------------------------------
searched = [
    {"channel": "GitHub REST API, unauthenticated, 2026-12-01 ~02:15 KST: repo, commits (main), branches, git/refs, tags, releases, issues+PRs (all states), events, activity, forks, contributors, deployments, pages, milestones, labels, stats/participation",
     "url": "https://api.github.com/repos/google-deepmind/phasecoder",
     "result": "UNCHANGED. HEAD 7db2e47c (committed 2026-08-03T23:50:54Z), pushed_at 2026-08-05T21:11:55Z, refs = refs/heads/main only; 0 tags, 0 releases, 0 issues, 0 PRs, 0 contributors listed, 0 deployments, pages 404, has_discussions false, has_wiki false; activity = one branch_creation 2026-08-05T21:11:55Z (activity JSON sha256 e4f4d86f... identical to the 2026-11-30 record, i.e. no push, force-push or branch deletion ever); events = 5 WatchEvents 2026-11-07..11-19; 5 forks (latest created 2026-10-25), all with pushed_at = the parent's, size 31430 = parent. Stars 30.",
     "sha256": {"gh.json": "78a88374ee9013ff201eca0d47487cfe5ffb6fed316d12794ecdef50d677f0bb", "commits": "5f6fd6c71398189bd373999e93060327ebd61a790ee46f457d57b8820bad07ca", "activity": "e4f4d86f0fa9be46614478d488f0b527eaadf04cc716ddb6f0588188e2ef626d", "refs": "31893fbe4089f591862041005385a58dd18ec614c4d14e9d0cb20a544bc193e3", "forks": "35abfe8766d92908e27e26e7d564864e106c4674515671650d8600dfa956b2e1", "events": "9fc24394bc4be5861414245d78896b0f37a64dd6d93b81f08e1c90cde77f14c4", "issues (empty)": "4f53cda18c2baa0c0354bb5f9a3ecbe5ed12ab4d8e11ba873c2f11161202b945"},
     "note": "gh.json hash differs from the 11-30 record (e3514a2a...) although every content field checked (HEAD, pushed_at, refs, counts, updated_at 2026-11-19T18:04:52Z) is unchanged; the earlier copy was in a cleared scratchpad, so the differing field could not be diffed. The unauthenticated rate limit (60/h) was exhausted during the search; PMLR repository commit queries therefore used raw.githubusercontent instead."},
    {"channel": "Local full git history .artifacts/src/phasecoder (git log --all, --diff-filter=D, fsck, ls-remote) and pristine export .artifacts/src/phasecoder-pristine-7db2e47c",
     "url": "git:.artifacts/src/phasecoder",
     "result": "6 commits (01cb5f41 2022-03-31 LICENSE; 242a4066 2026-04-20 'Initialize phasecoder.'; 64a7202c 2026-05-15 'Internal'; 50afe1b5 2026-05-27 'None'; 7b97c572 2026-06-10 'None'; 7db2e47c 2026-08-03 'Internal'), each with only PiperOrigin-RevId/Change-Id trailers; no file deleted in any commit; no dangling objects; ls-remote = HEAD + refs/heads/main. 26 paths ever existed; none is an evaluation, data-generation, VAD, recording-list or training script. No GCS, Kaggle, Hugging Face, Drive, TF Hub or Zenodo link in any revision (git grep over all revisions)."},
    {"channel": "arXiv e-print sources v1 and v2 (fetched 2026-12-01), abs v3",
     "url": "https://arxiv.org/e-print/2601.21124v1 ; https://arxiv.org/e-print/2601.21124v2 ; https://arxiv.org/abs/2601.21124v3",
     "result": "v1 source fetched for the first time (sha256 dbca276a..., 8 files); v2 source identical to the local copy (6320b4ef...). abs/2601.21124v3 = HTTP 404 (no v3). Full read of comments, \\iffalse blocks, bib and figure files: see findings N1-N4, N6.",
     "sha256": {"v1 e-print": "dbca276a8dd35f30b6c52d6c22a3b1bf9b15f1afc827e1be3d9c69a1fbbf8891", "v1 example_paper.tex": "ebb126f6acd3fc810c7089585a0f6c04b311ec6a71cec9e8107dc9ac0fbe4289", "v2 e-print": "6320b4ef6cc3e34fa2fd4cbaaab5474700e7d86f6b3c80774ad574770c0867e7", "v2 example_paper.tex": "1ab2a4078bff36ef2ee42d3042a3e43e86e31222c64d3b1e40a3c6d0d7733ad7"}},
    {"channel": "PMLR v306 record (raw.githubusercontent, proceedings page)",
     "url": "https://raw.githubusercontent.com/mlresearch/v306/gh-pages/_posts/2026-09-29-dementyev26a.md ; https://proceedings.mlr.press/v306/dementyev26a.html",
     "result": "UNCHANGED: post sha256 108d3d12... (= record), line 56 'extras: []'; PDF sha256 8b40fc3d... = local .artifacts/docs/phasecoder-pmlr.pdf; proceedings HTML links only the PDF, the edit link and the repository index (no supplementary, no code link).",
     "sha256": {"post": "108d3d1299626c6c91daafbf9c6468cd2b5545ccc5e1276dc5c9798ab919a094", "pdf": "8b40fc3dad005d053f78f32031bcbfe9c3d8e6b475c1ec9658b55e96db27084f"}},
    {"channel": "OpenReview forum tU3raVqvYe (api, api2, forum page), one request each",
     "url": "https://api2.openreview.net/notes?forum=tU3raVqvYe",
     "result": "UNAVAILABLE: api and api2 HTTP 403 ChallengeRequiredError (reqId 2026-11-30-16753268 / -16753321); forum page HTTP 307. Not bypassed. Wayback CDX: still only 307 captures (2026-10-06, 2026-10-08), no /pdf or /attachment capture."},
    {"channel": "Software Heritage and Wayback Machine for the repository",
     "url": "https://archive.softwareheritage.org/api/1/origin/https://github.com/google-deepmind/phasecoder/visits/ ; https://web.archive.org/cdx/search/cdx?url=github.com/google-deepmind/phasecoder&matchType=prefix",
     "result": "Software Heritage: origin not archived (404 NotFoundExc). Wayback: 0 captures of github.com/google-deepmind/phasecoder*, raw.githubusercontent.com/google-deepmind/phasecoder/* and icml.cc/virtual/2026/poster/61119. No historical copy that could differ from the git history exists."},
]

# ----------------------------------------------------------------------------------------------
findings = [
    {
        "id": "N1",
        "item": "Origin of the 4352-vs-4000 input-length conflict (colab git history + release STFT + paper training snippets)",
        "part": "A",
        "blocker": "input length per inference (PROTOCOL 2026-11-30 22:39 C1; research condition limitation 'the 33-frame input conflicts with the colab formula')",
        "official": True,
        "url_or_path": "git:.artifacts/src/phasecoder commits 64a7202c, 50afe1b5, 7db2e47c; .artifacts/src/phasecoder-pristine-7db2e47c; arXiv v1/v2 LaTeX",
        "revision": "phasecoder 50afe1b52282fcef652d29550c20a9fe55223d48 (introduced) .. 7db2e47c4653041d5a526236f6f61e44debf3efa (unchanged); arXiv v1, v2",
        "date": "colab body 2026-05-27T20:27:49Z; paper v1 2026-01-28, v2 2026-08-05",
        "file_and_lines": (
            "colab: 64a7202c had only a stub cell '#TODO: artemd - add colab for inference'; the full notebook (cell 11 = JSON lines 189-192 at 7db2e47c: "
            "'# Total samples = (num_frames - 1) * hop_size + window_size' / 'total_samples = (num_frames - 1) * hparams.hop_size + hparams.window_size') "
            "was added in 50afe1b5 (commit message 'None', PiperOrigin-RevId 922313919) and never modified (git diff 50afe1b5..7db2e47c -- colabs is empty); "
            "notebook metadata {'colab': {'private_outputs': true}} and 0 stored outputs, so no record of the shapes the authors saw. "
            "README at 64a7202c line 49: 'framed_audio = frame_audio(multimic, frame_length, frame_hop)' (a framing helper never released; frame_length not given). "
            "Release STFT: phasecoder_jax/utils.py:38-46 calls jax.scipy.signal.stft(nperseg=256, noverlap=128, nfft=256) with library defaults; "
            "jax/_src/scipy/signal.py:833-836 (installed copy, sha256 9cbd9135...) defaults boundary='zeros', padded=True. "
            "model_hparams.py:30,45 num_frames = 33 is read by no code (documentation only; the sinusoidal frame encoding accepts any length, phasecoder_model.py:57-71). "
            "Paper v2 L220 / v1 L165: '33 STFT frames (a total of 250 ms)'; v2 L271 / v1 L227: 'The resulting audio is segmented into 4 million 250 ms snippets' (training inputs = 4000 samples at 16 kHz); "
            "v2 L349: '250 ms non-overlapping audio frames'."
        ),
        "sha256": {"colab": "9f41aacfb04889c63b402b656bf1df2f68857c4a735c783b4de1ccfdd721ba22", "utils.py": "f9833a227c68c8fb262bf7387c3dd2f181850f3c58f3950953e55bfc8e209e37", "model_hparams.py": "2dd590788f2325ba44addf743b6ead6f4afea891cbade305f2ad0573cfe64416", "jax signal.py": "9cbd9135ad6fc4f8c3d0ccbac4b8ac5f4410abd5b2bad7956648d5a8ab4850c8", "v2 tex": "1ab2a4078bff36ef2ee42d3042a3e43e86e31222c64d3b1e40a3c6d0d7733ad7", "v1 tex": "ebb126f6acd3fc810c7089585a0f6c04b311ec6a71cec9e8107dc9ac0fbe4289", "check script": "see audit/phasecoder-strict-search-20261201/grid_and_frames_check.py"},
        "measured": "Release STFT frame count = ceil(n/128) + 1: 4000 -> 33, 4096 -> 33, 4352 -> 35; every n in 3969..4096 gives 33. 'Valid' framing without boundary padding (the colab formula's assumption): 4352 -> 33, 4000 -> 30 (grid_and_frames_check.py; scipy 1.18.1 stft cross-check gave the same counts).",
        "resolves": "Explains the conflict: the colab formula is the frame-count formula of an STFT without boundary padding, while the released get_mag_phase_features pads (jax defaults), so 4352 samples give 35 frames. The 4000-sample input is the only reading consistent with all of: the paper's 250 ms training snippets, '33 STFT frames = 250 ms', the release STFT and model_hparams. No commit message or comment explains the formula. Supports the 33-frame (4000-sample) choice already adopted (PROTOCOL 2026-11-30 22:39 C1); nothing new to register.",
        "does_not_resolve": "Whether the authors' internal pipeline (the unreleased frame_audio) framed exactly 4000 samples or any 3969-4096 for Table 1; the colab formula stays an inconsistency in official material (authors to confirm).",
        "status": "OFFICIAL PARTIAL",
    },
    {
        "id": "N2",
        "item": "Label grids reconstructed from the paper's own QA strings: Appendix-B grid with M = head classes - 1, both endpoints, natural signed range; the colab decode cell is the outlier",
        "part": "A (also C)",
        "blocker": "item 7 azimuth decoding grid (deep-search 2026-11-30 F8: CONFLICTING); basis of the post-hoc signed-grid amendment (PROTOCOL 2026-11-30 12:02, PC-1/PC-2)",
        "official": True,
        "url_or_path": "arXiv v2 LaTeX example_paper.tex (Appendix D Task 1 prompt and examples); README.md and colab at 7db2e47c",
        "revision": "arXiv v2 (identical lines in v1 L633-660 (DIST list v1 L650) and PMLR camera-ready); phasecoder 7db2e47c",
        "date": "2026-08-05 (v2); 2026-01-28 (v1)",
        "file_and_lines": (
            "v2 L736 DIST list (decimeters) [01,06,12,17,22,28,33,39,44,49,55,60]; v2 L743 example 'azimuth_degrees_1=010, elevation_degrees_1=-79, distance_meters_1=01, azimuth_degrees_2=180, elevation_degrees_2=000, distance_meters_2=44'; "
            "v2 L746 'azimuth_degrees_1=090, elevation_degrees_1=034, distance_meters_1=17'; v2 L734 AZ list = 36 strings 000..350; v2 L735 ELEV list = 000..180 (19 strings, inconsistent with the -79/034 examples); "
            "v2 L628-640 Appendix B grid g_j = v_min + j (v_max - v_min)/(M - 1); v2 L610 azimuth = atan2(y_s - c_y, x_s - c_x), L619 elevation = atan2(z_s - c_z, d_xy) (range [-90, 90]); "
            "README.md:75 'azimuth: (batch, 38) softmax over 360 deg in 10 deg bins (37 + no-source)', :76 'distance: (batch, 13) ... (0.1 to 6.0 m + no-source)', :77 'elevation: (batch, 18) ... (17 + no-source)'; "
            "colab JSON L290 azimuth_bins_deg = np.linspace(0, 360, 37, endpoint=False); L303 distance_bins_m = np.linspace(0.1, 6.0, hparams.num_output_distance) = 13 bins, i.e. the no-source class decoded as a distance."
        ),
        "sha256": {"v2 tex": "1ab2a4078bff36ef2ee42d3042a3e43e86e31222c64d3b1e40a3c6d0d7733ad7", "README.md": "9207d360bda5585e727ec41cb1e72f409aaa93d22c746f9c925c3c18a20b48b9", "colab": "9f41aacfb04889c63b402b656bf1df2f68857c4a735c783b4de1ccfdd721ba22", "check output (scratch)": "2e459006452f531b542f0472973b99f7e92127d2c71a8e6bb43e916749bb338d"},
        "measured": (
            "Distance: round(10*linspace(0.1, 6.0, 12)) equals the DIST list exactly; colab linspace(0.1, 6.0, 13) gives 01,06,11,16,21,26,31,35,40,45,50,55,60 (no match). "
            "Elevation: the example values {-79, 0, 34} all lie on round(linspace(-90, 90, 17)) (-78.75, 0, 33.75); not on linspace(-90,90,18), linspace(-90,90,17,endpoint=False) or a polar linspace(0,180,17). "
            "Azimuth: the examples {10, 90, 180} lie on the endpoint-inclusive 10-degree grid (signed -180..180 or 0..360, mod 360); 90 and 180 are not on the rounded colab grid (87.6/97.3, 175.1/184.9). "
            "The 37-point endpoint-inclusive grid mod 360 yields exactly the 36 AZ strings 000..350; the colab grid yields 37 distinct values."
        ),
        "resolves": (
            "Of the official sources, only the colab decode cell uses grids that are neither endpoint-inclusive nor M = classes - 1, and the same cell contradicts README:76 for distance (decodes the no-source class as a 13th distance). "
            "The paper's own QA strings were evidently generated (INFERENCE: -79 and 034 are not hand-picked values) with the Appendix-B formula, M = head classes - 1, both endpoints, and for elevation the natural signed atan2 range [-90, 90]. "
            "This is a score-independent, official-text basis for the 10-degree endpoint-inclusive azimuth grid adopted post hoc on 2026-11-30 12:02 (in addition to the release-twin synthetic control). It moves item 7 from CONFLICTING to OFFICIAL PARTIAL for the grid spacing/endpoints."
        ),
        "does_not_resolve": "The azimuth origin (v_min = -180 vs 0) is not printed: -180 remains INFERENCE (atan2 range of Appendix B eq. by analogy with the elevation evidence, plus the release-twin control audit/trackb-review-20261130/out/pc-direction-control-official.json). How Table 1 treated frames whose argmax is the no-source class is still unpublished.",
        "status": "OFFICIAL PARTIAL",
    },
    {
        "id": "N3",
        "item": "Authors' RSL-derived QA ground truth carries a 5-degree-offset azimuth (205)",
        "part": "A (RSL dev roster), C (RSL QA set)",
        "blocker": "item 1 RSL2019 development roster",
        "official": True,
        "url_or_path": "arXiv v2 LaTeX Appendix 'Sample Outputs of Failed and Successful Cases'",
        "revision": "arXiv v2 (v1 L1079-1099 identical)",
        "date": "2026-08-05",
        "file_and_lines": "v2 L1199 ground truth 'azimuth_degrees_1=180 ... distance_decimeters_1=17, transcript_2=[Only lawyers love millionaires.], azimuth_degrees_2=340, elevation_degrees_2=090, distance_decimeters_2=17'; v2 L1213 ground truth 'transcript_1=[Artificial intelligence is so real.], azimuth_degrees_1=205, elevation_degrees_1=090, distance_decimeters_1=17, ... azimuth_degrees_2=310'; v2 L512 RSL QA 'generated ... from the RSL train dataset'; v2 L343 'azimuths (0-350) at 10 deg resolution'; v2 L521 calls these examples 'synthetic LibriSpeech (Task 4)'.",
        "sha256": {"v2 tex": "1ab2a4078bff36ef2ee42d3042a3e43e86e31222c64d3b1e40a3c6d0d7733ad7"},
        "resolves": "INFERENCE (TIMIT-style phrases, constant elevation 090 and distance 17 dm = the 1.5 m RSL position on the 12-point distance grid): these are RSL2019 examples, and the authors' RSL 'train' data, which GI-DOA and Table 1 call the development set, included the 5-degree-offset positions, contradicting the paper's '10 deg resolution' sentence. Corroborates the existing figure analysis (evidence/inputs/phase-rsl-published-embeddings.json: 126 of 256 UMAP points at 5-degree midpoints) and favours the registered 'complete archive population' variant over the modulo-10 subset. Also shows that in the RSL QA ground truth the azimuth was not snapped to a 10-degree grid while the distance was.",
        "does_not_resolve": "The 26,199-recording roster itself, its speech-frame rule, and which positions entered Table 1 'RSL dev'. The paper's own cross-reference (L521) labels the examples as synthetic, so the RSL identification stays INFERENCE.",
        "status": "OFFICIAL PARTIAL",
    },
    {
        "id": "N4",
        "item": "Zero-shot cascade: encoder outputs at 160 ms hops with -1 = 'silence or invalid data'",
        "part": "C (zero-shot baseline); clue only for A",
        "blocker": "item 2 speech-frame / no-source handling (Table 1); Part C cascade configuration",
        "official": True,
        "url_or_path": "arXiv v2 LaTeX Section 4.2 Metrics and Appendix 'Zero-Shot Gemma Baseline'",
        "revision": "arXiv v2",
        "date": "2026-08-05",
        "file_and_lines": "v2 L515 'we ran PhaseCoder on the multichannel audio and extracted text data arrays for azimuth, elevation, and distance over time using 160 ms hops'; v2 L1223 'sampled every 0.160 seconds'; v2 L1227 'A value of -1 in any string indicates silence or invalid data for that specific time step'; L1224 'Azimuth: Horizontal angle (0 to 360 degrees)', L1225 'Elevation: Vertical angle (0 to 180 degrees)'; v2 L304 spatial tokens 'at the same 160 ms hop size'.",
        "sha256": {"v2 tex": "1ab2a4078bff36ef2ee42d3042a3e43e86e31222c64d3b1e40a3c6d0d7733ad7"},
        "resolves": "For Part C only: the authors' cascade ran the 250 ms encoder at a 160 ms hop (overlapping windows) and marked silence/invalid steps as -1 (INFERENCE: the no-source argmax). The elevation is re-expressed 0..180 in the cascade while the Task 1 examples use signed values (N2): conventions differ between the two LLM interfaces.",
        "does_not_resolve": "Table 1 uses non-overlapping 250 ms frames 'where speech is detected'; nothing here says whether that detection was the no-source class, a VAD, or LOCATA's labels. Window alignment for the 160 ms hop (centre/start, padding) is not stated.",
        "status": "OFFICIAL PARTIAL",
    },
    {
        "id": "N5",
        "item": "Repository: no evaluation, data-generation or level code in any revision; no external download channel",
        "part": "A, B, C",
        "blocker": "items 1-3, 6, 8; input level; Part C weights",
        "official": True,
        "url_or_path": "https://github.com/google-deepmind/phasecoder ; git:.artifacts/src/phasecoder",
        "revision": "all 6 commits 01cb5f41..7db2e47c",
        "date": "2026-12-01 check",
        "file_and_lines": "git log --all --diff-filter=D: empty; union of paths = checkpoints/v1/* (15), colabs/localization_demo_colab.ipynb, phasecoder_jax/{__init__,checkpoint_utils,model_hparams,model_transformer,phasecoder_model,utils}.py, README.md, requirements.txt, .gitignore, LICENSE, CONTRIBUTING.md; git grep over every revision for gs://, storage.googleapis, drive.google, kaggle, huggingface, tfhub, zenodo: none (only licence, arXiv, STARSS23 and GI-DOA IEEE 11027482 references). README colab link points to blob/main/phasecoder/colabs/... (a path that does not exist in the repository; INFERENCE: the internal monorepo path, cf. 64a7202c imports 'from phasecoder.phasecoder_jax import ...').",
        "sha256": {"activity": "e4f4d86f0fa9be46614478d488f0b527eaadf04cc716ddb6f0588188e2ef626d"},
        "resolves": "Confirms (again, now including deleted-file and all-revision link scans) that the release never contained Table 1 material, the 1.5M weights or Part C assets.",
        "does_not_resolve": "Everything listed under blocked.",
        "status": "OFFICIAL CONFIRMED",
    },
    {
        "id": "N6",
        "item": "arXiv v1 LaTeX (first read) and v2: commented-out text, \\iffalse blocks, uncited bibliography, figure metadata, v1->v2 changes",
        "part": "A, B, C",
        "blocker": "items 1-4, 7, 8; input level",
        "official": True,
        "url_or_path": "https://arxiv.org/e-print/2601.21124v1 ; https://arxiv.org/e-print/2601.21124v2",
        "revision": "v1 (source tarball mtime 2026-01-30), v2 (2026-08-07)",
        "date": "2026-01-28 / 2026-08-05",
        "file_and_lines": (
            "Commented/hidden: v1 L493-506 \\iffalse Impact Statement (assistive transcription; no method detail); v1 L508-509 commented acknowledgments; v1 L975 / v2 L1061 '%\\section{Ablation of Encoder}' (empty); "
            "v1 L980-988 / v2 L1066-1074 '%\\section{Encoder input features}' stub (Real/Imag STFT, IPD, GCC-PHAT; no text, no numbers); v1 L1037-1039 '%\\section{Curriculum effect}' ('four stage curriculum and ... no curriculum'; removed in v2); "
            "v1 L478 limitation 'training objective assumes static sources within the analysis window' (live in v1, commented in v2 L530). "
            "Uncited bib entries: EasyCom, STARSS23, ZYLIA ZM-1 (v1, v2), Android MicrophoneInfo (v2). "
            "v1->v2: v1 has no LOCATA Task 3 experiment and no trajectory figure (both added in v2 L364 and L1076-1087); v1 L324-325 Table 1 rows 'PhaseCoder 2-stage M (ours)' / 'PhaseCoder 2-stage S (ours)' (renamed '6M Medium' / '1.5M Small' in v2 L331-332); v1 L345-347 metrics sentence identical to v2 L349. "
            "Figures: model_architecture_v2.pdf, summary_fig.pdf, visualizing_embeddings_v2.pdf = Adobe Illustrator 29.7, all optional-content layers 'Layer 1' and none OFF (no hidden layer), no AIPrivateData; rsl_umap_*.pdf Matplotlib 3.10.6; trajectory_graph.png (1890x1438) carries only tEXt 'Software Matplotlib version3.10.6' and pHYs."
        ),
        "sha256": {"v1 e-print": "dbca276a8dd35f30b6c52d6c22a3b1bf9b15f1afc827e1be3d9c69a1fbbf8891", "v1 tex": "ebb126f6acd3fc810c7089585a0f6c04b311ec6a71cec9e8107dc9ac0fbe4289", "v1 bib": "e49daa8699f7d565c51df2b2c011ddfdb750fa70cfddd6306457cea0bf95db06", "v2 bib": "afd2adaad48db5e6c991e99cbe66f8b519fbd1baa5a0b94db96db37f75207415", "trajectory_graph.png": "1356519d8f47ad445bec99a0edc401e17272d30311f49bd3e05d61a345e29a2e"},
        "resolves": "No hidden text states a recording list, VAD/speech-frame rule, multi-source scoring, decoding, Acc@10 boundary, input level, source level, RIR normalisation or SNR beyond the published -5..15 dB. Part B detail (official): the 1.5M model was also trained with the two-stage schedule (v1 label '2-stage S'). The Task 3 result (condition 43d14d53) first appeared in v2.",
        "does_not_resolve": "All Strict blockers.",
        "status": "OFFICIAL CONFIRMED",
        "note": "Absence finding: the LaTeX of every public version has now been read in full, including comments.",
    },
    {
        "id": "N7",
        "item": "Input level / training-data scaling",
        "part": "A",
        "blocker": "input level (PROTOCOL PHASE 5 item 2)",
        "official": True,
        "url_or_path": "arXiv v1/v2 LaTeX Sec. 3.2 and 4.2; repository all revisions",
        "revision": "arXiv v1, v2; phasecoder 01cb5f41..7db2e47c",
        "date": "2026-12-01",
        "file_and_lines": "v2 L269-276 (LibriSpeech * image-source RIRs, 1.5M RIRs, RT60 0.08-1.42 s, 4M 250 ms snippets, Freesound distractors at SNR -5..15 dB, 5 % speech dropout -> silence) - no source level, RIR normalisation, peak/RMS normalisation or gain; v2 L507 'A constant gain of 10 dB was added to all audio to ensure adequate loudness for transcription' (Gemma mono input only); the only 'normalization' strings in v1/v2 are the \\normalfont macro; utils.py:38-55 has no scaling in any revision (64a7202c..7db2e47c diff touches only hparams plumbing and imports).",
        "sha256": {"v2 tex": "1ab2a4078bff36ef2ee42d3042a3e43e86e31222c64d3b1e40a3c6d0d7733ad7", "v1 tex": "ebb126f6acd3fc810c7089585a0f6c04b311ec6a71cec9e8107dc9ac0fbe4289"},
        "resolves": "Confirms with the v1 source (new) the 2026-11-30 conclusion S1-S13: no official input-scale rule.",
        "does_not_resolve": "Input level stays without an official basis; the frozen causal gain remains a research condition.",
        "status": "OFFICIAL CONFIRMED",
    },
    {
        "id": "N8",
        "item": "Part B: 1.5M Small encoder",
        "part": "B",
        "blocker": "item 8 checkpoint",
        "official": True,
        "url_or_path": "repository all revisions; arXiv v2 L1136-1150 (Table 'PhaseCoder Model Configurations'); v1 L325",
        "revision": "7db2e47c; arXiv v1/v2",
        "date": "2026-12-01",
        "file_and_lines": "v2 L1147 'Small & 256 & 2 & 256 & 2 & 1.5M'; v1 L325 'PhaseCoder 2-stage S (ours) & 1.5M & 22.12 & 28.03 & 27.77 & 45.73 & 12.87 & 40.00'; checkpoints/v1 is the only checkpoint path ever committed.",
        "sha256": {},
        "resolves": "Architecture and two-stage training are public; weights are not (repository, every revision; external hubs: see web_channels).",
        "does_not_resolve": "The checkpoint. Retraining would not be an official reproduction.",
        "status": "UNAVAILABLE",
    },
    {
        "id": "N9",
        "item": "Part C: what is public vs missing (configuration inventory)",
        "part": "C",
        "blocker": "full-system weights and evaluation configuration",
        "official": True,
        "url_or_path": "arXiv v2 LaTeX Sec. 3.3, 4.2, Appendix C-D, zero-shot appendix",
        "revision": "arXiv v2",
        "date": "2026-08-05",
        "file_and_lines": "L300 backbone gemma-3n-e4b-it, original USM audio encoder unmodified; L302 projector = Linear(256->2048) + GELU + Linear(2048->2048); L304 188 audio tokens per 30 s, spatial tokens at 160 ms hop, BSA/ESA 'mapped from unused tokens in the model's vocabulary' (token ids not given), sequence [BSA][Spatial T1..T188][ESA][BoA][Audio T1..T188][EoA]; L309 LoRA all layers r=8, alpha=16, dropout 0.1, projector from scratch; L311 1 x H100, batch 1, grad-accum 8, 5-stage curriculum, lr 4e-5 linear decay no warm-up; L653-667 curriculum table; L288 QA data: LibriSpeech + synthetic 8-mic RIRs, no noise, <=15 s, two segments concatenated, 5 % speaker drop, <=5000 examples per task; L507 eval mono = channel mean + 10 dB, 512 examples per task; L512 RSL QA from RSL train with Gemini Flash 3.0 transcripts matched by difflib; L515 WER > 3.0 filtered, greedy, max 1024 new tokens; Appendix D prompts L673-1060 (Task 4 targeted transcription L959-1060).",
        "sha256": {"v2 tex": "1ab2a4078bff36ef2ee42d3042a3e43e86e31222c64d3b1e40a3c6d0d7733ad7"},
        "resolves": "Configuration is documented as far as listed (mostly already in the 11-30 record F13). New details: prompt internal inconsistencies (Task 1 ELEV list 000-180 vs example answers -79/034; field named distance_meters but valued in decimeters) and the zero-shot -1 convention (N4).",
        "does_not_resolve": "LoRA adapter, projector weights, BSA/ESA token ids, the 160 ms-hop window placement, the QA datasets, Task 4 accuracy scorer and all evaluation scripts are unreleased.",
        "status": "OFFICIAL PARTIAL",
    },
]

W = S + "/web"
web_searched = [
    {"channel": "Kaggle Models API and TF Hub", "url": "https://www.kaggle.com/api/v1/models/list?search=phasecoder ; https://tfhub.dev/google/phasecoder",
     "result": "search=phasecoder 200 with totalResults 0 (saved kaggle_models_search_phasecoder.json sha256 760a66cf...); 'spatial audio', 'sound localization', 'direction of arrival', 'microphone array' 0; owner=google search 'spatial' -> Perch, PaliGemma-2 only; none of 124 google / 13 deepmind models is spatial; kaggle.com/models/{google,deepmind}/phasecoder 404; tfhub.dev/google/phasecoder 302 to the generic Kaggle redirect. Kaggle Gemma 3n card: 0 'spatial' hits."},
    {"channel": "Hugging Face (models/datasets/spaces search, google and google-deepmind orgs, papers page, author accounts, Gemma 3n cards)", "url": "https://huggingface.co/api/models?search=phasecoder",
     "result": "0 results for 'phasecoder' in models, datasets, spaces; google org (1,000 models listed, hf_google_models.json sha256 a86e66e0...) has no spatial/phase/DOA repository; google-deepmind org 0 repositories; huggingface.co/papers/2601.21124 404; /api/arxiv/{2601.21124,2610.05610,2611.00402}/repos empty; accounts adementyev (created 2025-07-25) and anuragkr90 exist with 0 repositories (INFERENCE: the authors); Getreuer/Hersek handles 404; google/gemma-3n-E4B-it and -E2B-it rendered cards (2025-07-14, gated) 0 hits for spatial/PhaseCoder."},
    {"channel": "Google docs and repositories for Gemma", "url": "https://ai.google.dev/gemma/docs/capabilities/audio ; github.com/google-gemini/gemma-cookbook ; github.com/google-gemini/cookbook ; github.com/google-deepmind/gemma",
     "result": "Gemma audio docs (sha256 86545f25...): 'Audio data is processed as a single audio channel.' No spatial/PhaseCoder path in stock Gemma 3n or in the cookbooks (the cookbook's 'Spatial_understanding' notebooks are image-based). Gemma 4 Technical Report (arXiv 2607.02770v2): 0 hits."},
    {"channel": "Authors' pages and accounts", "url": "https://adementyev.github.io ; getreuer.info ; anuragkr90.github.io ; MIT Media Lab (Zulfikar) ; Google Scholar (Dementyev, public)",
     "result": "adementyev.github.io (sha256 98ab5c11...) news '[July 2026] Presenting PhaseCoder at ICML 2026', links arXiv/GitHub/PDF only; /phasecoder 404; artemdementyev.com, wazeerzulfikar.com no connection; google-deepmind.github.io/phasecoder 404; getreuer.info, anuragkr90.github.io, MIT page: no PhaseCoder material; no page found for Hersek or Vivek Kumar; Scholar: 2026 papers = PhaseCoder, SEA-LM, SPHERE (+ patents). X/Twitter, LinkedIn not attempted (login walls)."},
    {"channel": "ICML 2026 virtual poster page", "url": "https://icml.cc/virtual/2026/poster/61119",
     "result": "Reachable today (200, sha256 6cc1dd00...; unreachable on 11-30). Links only the poster PNG and OpenReview; no slides, video or code link; lay summary 'training our model on millions of randomized microphone layouts'. No SlidesLive/YouTube page found by web search."},
    {"channel": "arXiv author/title queries and follow-ups", "url": "http://export.arxiv.org/api/query?search_query=au:Dementyev (also Getreuer, Hersek, Zulfikar, V. Kumar, 'phasecoder')",
     "result": "Follow-ups by the author group: SPHERE 2611.00402v1 (2026-10-30; finding N10) and SEA-LM 2610.05610v1/v2 (2026-10-04/07; finding N11). Dual-BEATs 2607.08800 only cites PhaseCoder. arXiv HTML 2601.21124v2 (sha256 46b5352a...) built from the same LaTeX: nothing extra."},
    {"channel": "Related Google code by the authors", "url": "github.com/google/audio-to-tactile (HEAD d3f449fd, 2024-08) ; github.com/google-deepmind/speech-compass (HEAD e44bd935, 2026-07-03)",
     "result": "No image-source RIR generator, no PhaseCoder data generator, no level rule (speech-compass: GCC-PHAT/TDOA/beamformer C code and the Android app). Google Patents titles by the inventors: nothing PhaseCoder-like (titles only)."},
]
web_findings = [
    {
        "id": "N10",
        "item": "SPHERE (Google, co-authored by the PhaseCoder first author) feeds 'pretrained PhaseCoder' with unit-range waveforms: int16 / 32768, no loudness normalisation",
        "part": "A",
        "blocker": "input amplitude convention / input level (PROTOCOL PHASE 5 item 2)",
        "official": True,
        "url_or_path": "https://arxiv.org/abs/2611.00402v1 (source arXiv-2611.00402v1.tar.gz, dataset_only_update_v3.tex)",
        "revision": "arXiv 2611.00402v1",
        "date": "2026-10-30",
        "file_and_lines": "dataset_only_update_v3.tex L22-27 authors 'Bala Manikya Prasad Puram, Chandan K A Reddy, Artem Dementyev', Google LLC; L131 'Prior to feature extraction, waveforms are normalized to $[-1.0, 1.0]$ by scaling the 16-bit integer representation by $32768.0$.'; L237 'augments the Mel baseline with pretrained PhaseCoder \\cite{dementyev2026phasecoder} representations ... This vector is z-score normalized' (embedding, after the encoder); L128 augmentation includes gains (training of SPHERE's own model); 16 kHz binaural 10 s inputs (L184-189).",
        "sha256": {"e-print": "ddd41ebee9fed0852fe275977dea8d16e3f7a16632b9d3716624dc4121147d81", "tex": "6ee8fb84eff06b88ba1fb4fba55668457dc52b6bd74ab31d999f11feb95f223b", "html": "f38e93e5a4e74c27e8b2c2dc75bb9478f0f1c760915f21de8983759c77a5d279"},
        "resolves": "First official statement of the waveform amplitude convention used with PhaseCoder by its authors' group: unit full scale (int16/32768), with no peak/RMS/loudness normalisation before feature extraction. It agrees with the convention of all project runs (dBFS re 1.0) and contradicts the colab's real-WAV option (colab JSON L221-224, 'wav_data[:total_samples].astype(np.float32)' with no scaling, i.e. +90.3 dB for int16 files; the project's earlier probe 'colab-wav-cast' in evidence/inputs/phase-real-wav-cast.json gave no-source 0.99 that way on an RSL test file). INFERENCE: the authors' group does not normalise levels before PhaseCoder, so the native-level (no-gain) input is the reading closest to official practice.",
        "does_not_resolve": "Not the PhaseCoder paper, not localization, binaural 2-channel use; it names neither the checkpoint (released 6M or other) nor the microphone coordinates nor the framing. It gives no level for PhaseCoder's training data and no rule for quiet recordings such as LOCATA (-62 to -48 dBFS). The frozen causal gain stays a research condition without official basis.",
        "status": "OFFICIAL PARTIAL",
    },
    {
        "id": "N11",
        "item": "SEA-LM (UMD + Google/DeepMind, co-authors Hersek, Dementyev, A. Kumar)",
        "part": "C (context only)",
        "blocker": "none settled",
        "official": True,
        "url_or_path": "https://arxiv.org/abs/2610.05610v2 (source iclr2027_conference.tex)",
        "revision": "arXiv 2610.05610v2",
        "date": "2026-10-07",
        "file_and_lines": "iclr2027_conference.tex L108 'PhaseCoder ... supports arbitrary raw arrays and targeted transcription, but its LLM is trained on non-overlapping speech-only scenes, treats non-speech sounds as distractors, and does not model device acoustics'; L1103 cites PhaseCoder's microphone-count result. Own encoder (FOACoder) on Gemma-4-E4B-it, LoRA r 128 / alpha 256; no PhaseCoder reuse, no code release.",
        "sha256": {"tex": "d6f36a9b3f1ef1c7393fb2705ed7bd92d04e2117ca8b6f1829634b944aed3795", "html": "e54f14b3066e445205d028aab0896fcbfa733d1f1344df805c5951ff8c159ede"},
        "resolves": "Nothing: restates the PhaseCoder paper.",
        "does_not_resolve": "Any PhaseCoder evaluation list, rule, level or Part C asset.",
        "status": "OFFICIAL PARTIAL",
        "note": "Official in authorship only; no PhaseCoder protocol content.",
    },
    {
        "id": "N12",
        "item": "v2 abstract: 'Our models are publicly released' (plural) while only the 6M checkpoint exists",
        "part": "B",
        "blocker": "item 8 (1.5M checkpoint)",
        "official": True,
        "url_or_path": "arXiv v2 LaTeX",
        "revision": "arXiv v2 (sentence absent in v1)",
        "date": "2026-08-05",
        "file_and_lines": "v2 L142 'Our models are publicly released at \\url{https://github.com/google-deepmind/phasecoder}.'",
        "sha256": {"v2 tex": "1ab2a4078bff36ef2ee42d3042a3e43e86e31222c64d3b1e40a3c6d0d7733ad7"},
        "resolves": "Nothing; INFERENCE: either 'models' is loose wording or a release of more than checkpoints/v1 was intended. Useful wording for a follow-up request to the authors (item 8).",
        "does_not_resolve": "The 1.5M weights remain absent from every channel checked.",
        "status": "CONFLICTING",
    },
    {
        "id": "N13",
        "item": "Third-party replication Daniellb12/PhaseCoder",
        "part": "A (level, LOCATA framing)",
        "blocker": "input level; speech-frame rule",
        "official": False,
        "url_or_path": "https://github.com/Daniellb12/PhaseCoder",
        "revision": "pushed 2026-05-13 (raw files read)",
        "date": "2026-05-13",
        "file_and_lines": "librispeech_source.py L408-411 'Peak-normalize to 0.8' (0.7 in the toy generator, generate_toy_dataset_with_human_speech.py L288-289); LOCATA loader takes 250 ms windows with no VAD.",
        "sha256": {"repo page": "890c0ae730b7d1cfdd6894077f26dc2e396ef4b6eba1954d1fc7128c44753c2b"},
        "resolves": "Nothing official; the replicator's own choices.",
        "does_not_resolve": "Everything.",
        "status": "THIRD-PARTY CLUE",
    },
]

record["searched"] = searched + web_searched
record["findings"] = findings + web_findings

record["speech_frame_rule_reading"] = {
    "status": "UNVERIFIED (official-text reading, not confirmed by the authors)",
    "text": (
        "The only speech detector defined anywhere in the official material is the encoder's own extra class: v2 L257 'An extra label is added to each class to indicate the absence of speech' (v1 L213); "
        "Table 1 is 'evaluated on 250 ms non-overlapping audio frames where speech is detected' (v2 L349, v1 L345); the colab prints 'No source detected' for class 37 (colab JSON L300); the zero-shot cascade marks such steps -1 'silence or invalid' (N4); "
        "no VAD tool, threshold or LOCATA VAD file is named. Reading R1: scored frames = frames whose argmax is not the absence-of-speech class. Reading R2: frames marked by an external VAD / LOCATA labels (the comparator GI-DOAEnet used WebRTC VAD). "
        "Both readings were already registered as diagnostics (PROTOCOL 'PhaseCoder moving-source evaluation': 'MAE among detected directions' and 'MAE conditional on official speech activity'; validity study 'conditional' metrics). Nothing found today confirms either one."
    ),
}

record["parts_summary"] = {
    "A": {
        "resolved_or_strengthened": [
            "N1: why the colab gives 4352 samples (valid-framing formula vs the release's padded STFT); 4000 samples = the paper's 250 ms training snippets and 33 frames under the release STFT (OFFICIAL PARTIAL).",
            "N2: azimuth grid spacing/endpoints: every official source except the colab decode cell implies the Appendix-B endpoint-inclusive grid with M = classes - 1; the paper's own QA strings reproduce it exactly for distance and elevation (OFFICIAL PARTIAL; was CONFLICTING).",
            "N10: amplitude convention: unit full scale (int16/32768), no normalisation, in the authors' group's later pipeline (OFFICIAL PARTIAL).",
            "N3: authors' RSL data include the 5-degree-offset positions (OFFICIAL PARTIAL, corroborating).",
        ],
        "still_blocked": [
            "RSL2019 development roster (26,199) - no list anywhere.",
            "Speech-frame rule for Table 1 - R1 vs R2 unresolved (speech_frame_rule_reading).",
            "LOCATA: which 14 of the 15 public NAO Task 2 recordings; Task 3 recording list/count; multi-source frame scoring; meaning of 'averaged across the official development and test sets'.",
            "Azimuth origin (-180 vs 0) not printed (INFERENCE + synthetic control); no-source handling in scoring; Acc@10 <= vs <; elevation ignored?",
            "Input level for quiet recordings: no official rule (N7, N10).",
            "RSL_100_210_F001_30.wav 4-channel version; ReSpeaker 0-degree reference in the microphone frame (RSL test).",
            "Loader: checkpoints/v1 lacks _METADATA/_CHECKPOINT_METADATA (11-30 F5; unchanged).",
        ],
    },
    "B": {"resolved_or_strengthened": ["Architecture (Small 256/2/256/2) and two-stage training ('2-stage S', v1 L325) are public (N6, N8)."],
          "still_blocked": ["The 1.5M checkpoint: absent from the repository (all revisions), Kaggle, TF Hub, Hugging Face, PMLR, arXiv, author pages; v2 abstract 'Our models are publicly released' conflicts (N12)."]},
    "C": {"resolved_or_strengthened": ["Configuration inventory (N9) and the zero-shot cascade convention (N4) are public; Gemma docs confirm stock Gemma 3n has a single audio channel only."],
          "still_blocked": ["LoRA adapter, spatial projector weights, BSA/ESA token ids, 160 ms-hop window placement, synthetic and RSL QA datasets (Gemini-transcribed), Task 1-4 scorers and inference scripts: unreleased everywhere checked; base model licence-gated (user action). Not among the 149 conditions."]},
}

paths_common = [
    "github.com/google-deepmind/phasecoder (API + all 6 commits + forks)",
    "arXiv 2601.21124 v1/v2 LaTeX incl. comments, bib, figures; v3 404; arXiv HTML v2",
    "PMLR v306 post/PDF/HTML",
    "OpenReview tU3raVqvYe (403/307; Wayback 307 only)",
    "ICML virtual page 61119",
    "Kaggle Models, TF Hub, Hugging Face (orgs, search, papers, author accounts)",
    "Software Heritage, Wayback",
    "author pages, Google Scholar, arXiv author queries, SPHERE 2611.00402, SEA-LM 2610.05610",
]
record["conditions"] = [
    {"condition_id": "phasecoder-41534eecf1a97d19", "row": "6M Medium, RSL2019 dev, MAE 4.33 / Acc@10 95.54", "status": "BLOCKED (unchanged)",
     "new_today": ["N1 input length 4000 (supports adopted)", "N2 grid spacing (Appendix grid)", "N3 5-degree positions in authors' RSL data", "N10 unit-range amplitude"],
     "still_blocked": ["dev roster (26,199) unknown", "speech-frame rule (no VAD named; R1/R2)", "no-source handling and azimuth origin", "stereo member RSL_100_210_F001_30.wav", "ReSpeaker 0-degree reference"],
     "paths_checked": paths_common + ["evidence/inputs/phase-rsl-published-embeddings.json (prior figure analysis)"],
     "can_become_strict_with_public_material": False},
    {"condition_id": "phasecoder-dc7ab2d6036ceff6", "row": "6M Medium, RSL2019 test (80), MAE 11.63 / Acc@10 82.31", "status": "BLOCKED (unchanged)",
     "new_today": ["N1", "N2", "N10"],
     "still_blocked": ["speech-frame rule (R1/R2 unconfirmed; comparator used WebRTC VAD)", "ReSpeaker 0-degree reference relative to the microphone frame (not in public documentation)", "no-source handling, azimuth origin, Acc@10 boundary"],
     "paths_checked": paths_common + ["RSL2019 test_data/Readme.txt (11-30 F10)"],
     "can_become_strict_with_public_material": False},
    {"condition_id": "phasecoder-5ae45567aeca9d7a", "row": "6M Medium, LOCATA Task 1+2 NAO mics 1-8, dev+eval, MAE 7.44 / Acc@10 86.96", "status": "BLOCKED (unchanged)",
     "new_today": ["N1", "N2", "N10"],
     "still_blocked": ["which 14 of 15 public Task 2 recordings (v1 L340 and v2 L345 give only the counts 16 and 14)", "speech-frame rule (R1 vs LOCATA VAD)", "multi-source frame scoring", "dev/eval averaging rule", "input level (LOCATA -62..-48 dBFS: native input leaves most speech frames 'absence of speech')"],
     "paths_checked": paths_common + ["LOCATA documentation and sap_locata_eval (11-30 F9)", "GI-DOAEnet paper (comparator, known)"],
     "can_become_strict_with_public_material": False},
    {"condition_id": "phasecoder-43d14d5387a7d3bd", "row": "6M Medium, LOCATA Task 3 (moving source), MAE 9.85", "status": "BLOCKED (unchanged)",
     "new_today": ["N6: the Task 3 experiment and trajectory plot first appear in v2 (absent from v1)", "N1", "N2", "N10"],
     "still_blocked": ["recording list/count not stated (public: 3 dev + 5 eval)", "speech mask and silence rule", "averaging rule", "input level"],
     "paths_checked": paths_common + ["v2 L364, L1076-1087 (trajectory_graph.png metadata: Matplotlib only)"],
     "can_become_strict_with_public_material": False},
    {"condition_id": "phasecoder-93edd60c57a3e67a", "row": "1.5M Small, RSL2019 dev, MAE 22.12 / Acc@10 28.03", "status": "BLOCKED (asset, unchanged)",
     "new_today": ["N6/N8: Small also two-stage trained", "N12 'models' wording"],
     "still_blocked": ["1.5M checkpoint unreleased", "all blockers of phasecoder-41534eecf1a97d19"],
     "paths_checked": paths_common, "can_become_strict_with_public_material": False},
    {"condition_id": "phasecoder-66dee0996bed961e", "row": "1.5M Small, RSL2019 test, MAE 27.77 / Acc@10 45.73", "status": "BLOCKED (asset, unchanged)",
     "new_today": ["N8", "N12"], "still_blocked": ["1.5M checkpoint unreleased", "all blockers of phasecoder-dc7ab2d6036ceff6"],
     "paths_checked": paths_common, "can_become_strict_with_public_material": False},
    {"condition_id": "phasecoder-c683d08799e3d716", "row": "1.5M Small, LOCATA Task 1+2, MAE 12.87 / Acc@10 40.00", "status": "BLOCKED (asset, unchanged)",
     "new_today": ["N8", "N12"], "still_blocked": ["1.5M checkpoint unreleased", "all blockers of phasecoder-5ae45567aeca9d7a"],
     "paths_checked": paths_common, "can_become_strict_with_public_material": False},
]

record["proposed_experiment"] = {
    "required_for_strict": "None. No official basis for the evaluation protocol (rosters, speech-frame rule, multi-source scoring) or for an input level was found, so no experiment can move a registered condition to Strict. Nothing was run.",
    "documentation_amendment (no run)": "Add N2 (paper QA strings reproduce the Appendix-B grid with M = classes - 1, endpoint-inclusive; colab decode cell inconsistent with README:76) and N1 (origin of 4352) to the recorded basis of the 2026-11-30 12:02 signed-grid amendment and of the 33-frame choice. Numbers unchanged; the grid stays labelled post hoc because it was adopted after a score was seen.",
    "optional_independent_evaluation (register first; never Strict)": {
        "name": "PhaseCoder 6M, official-text reading R1 at native level",
        "basis": "N10 (unit-range input, no normalisation), N1 (4000-sample non-overlapping frames), N2 (signed endpoint-inclusive grid), v2 L257 + L349 (frames 'where speech is detected' read as the model's own absence-of-speech class).",
        "fixed_in_advance": [
            "Model: pristine 7db2e47c export, checkpoints/v1 with the disclosed generated _METADATA, unmodified load_model/eval_step; CPU.",
            "Input: float waveform = integer PCM / 2^(bits-1) (unit full scale, SPHERE L131), no gain; 16 kHz by the already-registered resample_poly(1, 3) for 48 kHz sources; non-overlapping 4000-sample frames from sample 0, last partial frame dropped.",
            "Decoding: argmax over 38 classes; class 37 = absence of speech; directions on g_j = -180 + 10 j (j = 0..36).",
            "Scored frames, primary R1: argmax != 37. Secondary (reported, not chosen): R1 AND reference speech (LOCATA official VAD >= 50 % of frame; RSL: the existing comparator-derived WebRTC rule), and R2 alone with no-source counted as an error; coverage of each rule reported.",
            "Metrics: e = |((pred - truth + 180) mod 360) - 180| (azimuth only); MAE; Acc@10 with e <= 10 (also < 10). Pooled over frames; LOCATA also the mean of the dev and eval values.",
            "Populations: RSL test (80); RSL dev complete archive (25,919) and the registered modulo-10 subset; LOCATA NAO Task 1 (16) and Task 2 (all 15 public; the 15 leave-one-out 14-subsets reported as a range, none selected); Task 3 (8). 1.5M rows not runnable.",
            "Comparison with Table 1: descriptive only; no parameter may be changed after any result.",
        ],
        "exposure_to_disclose": "LOCATA eval Task 1/2 already scored at native level, 33 frames, signed grid with the R1-AND-VAD rule (validity study: conditional MAE 5.5 deg / Acc@10 85.3 %, n = 68); LOCATA eval Task 3 and all RSL sets have earlier 'detected-direction' diagnostics at 4352 samples. The rule above was formulated from official text, but these populations are not unseen, so the result is an independent evaluation, not a Strict test.",
        "why_not_strict_even_if_it_matches": "R1 is an unconfirmed reading; the RSL dev roster and the LOCATA 14-recording list are unknown; the azimuth origin is inferred; the 1.5M checkpoint is absent.",
    },
    "optional_control_for_part_A_secondary_heads (register first; synthetic only, never LOCATA/RSL)": "If elevation or distance outputs are ever used: free-field synthetic sources (8 azimuths x elevations {-60,-30,0,30,60} deg x distances {0.6, 1.2, 2.2, 3.3} m) on the STARSS23 tetrahedral and NAO-8 geometries, dry speech at -26 dBFS, 4000-sample frames; decode elevation with linspace(-90, 90, 17) vs linspace(0, 180, 17) and distance with linspace(0.1, 6.0, 12) vs the colab's linspace(0.1, 6.0, 13); criterion fixed now: the grid with the lower median absolute error on these known positions is adopted for that head only; azimuth untouched.",
}
record["strict_possible_with_public_material"] = {
    "answer": False,
    "reason": "All 7 registered conditions stay BLOCKED. 6M rows: RSL dev roster, the Table 1 speech-frame rule, the LOCATA 14-recording list and multi-source rule, and the Task 3 list are published nowhere (repository all revisions, arXiv v1/v2 LaTeX incl. comments, PMLR, ICML page, Kaggle, TF Hub, Hugging Face, author pages, follow-up papers); OpenReview is unreadable without a browser challenge. 1.5M rows: checkpoint absent from every channel.",
    "remaining_routes": [
        "Author reply to the user's request (items 1-9; add: confirm 4000-sample framing vs the colab formula, confirm v_min = -180 and endpoint-inclusive M = 37, confirm whether 'speech is detected' means the model's absence-of-speech class or a VAD, confirm int16/32768 input with no level normalisation, and the meaning of 'Our models are publicly released').",
        "USER ACTION (optional): open https://openreview.net/forum?id=tU3raVqvYe in a normal browser and report whether a supplementary attachment or an author response on evaluation exists.",
    ],
}
record["downloads_for_audit"] = {
    "dir": S,
    "files": ["arxiv-v1.src, arxiv-v2.src and extracted arxiv-v1/, arxiv-v2/", "net/*.json (GitHub API), net/pmlr.pdf, net/pmlr_post.md, net/swh_visits.json", "grid_check_out.json", "web/ (web-channel copies: arXiv-2611.00402v1.tar.gz, src_sphere/, src_sealm/, icml2026_poster_61119.html, kaggle_*.json, hf_*.json, author pages, daniellb12_raw/)"],
    "note": "scratchpad; may be cleared. Hashes are recorded in the findings.",
}
record["scripts"] = {
    "audit/phasecoder-strict-search-20261201/grid_and_frames_check.py": "arithmetic on official text only (QA strings vs candidate grids; STFT frame counts); run: python3 -I grid_and_frames_check.py <v2 example_paper.tex>",
    "audit/phasecoder-strict-search-20261201/build_record.py": "writes this JSON",
}

json.dump(record, open(sys.argv[-1], "w"), indent=1, ensure_ascii=False)
print("wrote", sys.argv[-1])
