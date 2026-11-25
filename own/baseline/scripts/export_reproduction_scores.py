"""Export measured values for all 16 baselines with explicit score provenance and comparison scope."""
import argparse
import csv
import json
from decimal import Decimal
from pathlib import Path
from statistics import mean

from common.file_hash import sha256_file
from scripts.verify_reproduction_release import displayed

BASE = Path("results/audit_16")
CONFIRM = BASE / "confirm_20261125"


def read(path):
    return json.loads(path.read_text())


def export(grades, output):
    ledger = read(grades)["Track_A"]
    rows = []
    def row(model, condition, paper_metric, published, observed_metric, measured, gap, source, evidence, condition_verified=""):
        verdict = ledger[model]
        rows.append(dict(model=model, condition=condition, published_metric=paper_metric, published=published,
                         measured_metric=observed_metric, measured=format(measured,".10g"),
                         measured_minus_published=(format(Decimal(str(measured))-Decimal(published),".8f")
                                                   if gap else ""),
                         measurement_origin=source, grade=verdict["grade"],
                         paper_comparison_eligible=verdict["paper_comparison_eligible"],
                         independently_verified_condition=condition_verified,
                         evidence=str(evidence), evidence_sha256=sha256_file(evidence),
                         unresolved=verdict["unresolved_paper_condition"]))
    def paired(model, condition, metric, target, value, source, path, condition_verified=""):
        row(model,condition,metric,target,metric,value,True,source,path,condition_verified)

    path = CONFIRM/"community.json"
    paired("pyannote_community1","AMI SDM, 16","DER %","19.9",read(path)["dscore_DER_percent"],"original-wave inference and full scoring",path)
    path = CONFIRM/"community_sdm_condition/verified.json"
    condition = read(path)
    if (condition["meetings"] != 16 or condition["equal_acoustic_outputs"] != 16 or
            len(set(condition["installation_paths"])) != 2 or len(condition["native_DER_percent"]) != 2 or
            condition["collar_seconds"] != 0 or not condition["score_overlap"] or
            not all(displayed(v,condition["published_DER_percent"]) for v in condition["native_DER_percent"])):
        raise ValueError("Original AMI SDM condition does not qualify for a verified comparison")
    for run, value in enumerate(condition["native_DER_percent"], start=1):
        paired("pyannote_community1",f"AMI SDM, 16, independent installation {run}","DER %","19.9",value,
               "raw waveform inference, pinned official annotations and pyannote.metrics 4.1",path,
               "Community-1 original AMI SDM test, zero collar, overlap scored, estimated count")
    path = CONFIRM/"community_ihm_gpu.json"
    paired("pyannote_community1","AMI IHM mix, 16","DER %","17.0",100*read(path)["DER"],
           "fresh GPU inference in reverse meeting order; pyannote.metrics 4.1 zero collar, overlap scored",path)
    path = CONFIRM/"community_ihm_verified.json"
    headset = read(path)
    for label,value in zip(("CPU","GPU"),headset["native_DER_percent"],strict=True):
        paired("pyannote_community1",f"Original AMI IHM test, all 16 meetings, {label} installation",
               "DER %",headset["published_DER_percent"],value,"independent raw-wave inference with direct NIST and native scoring",
               path,headset["benchmark"])
    path = CONFIRM/"community_ali_score.json"
    ali = read(path)["DER_percent"]
    row("pyannote_community1","AliMeeting test, channel 1, 20","DER %","20.3","DER %",ali["publisher_TextGrid"],True,
        "fresh original-wave inference, original TextGrid, full recording UEM; publisher score UEM unverified",path)
    row("pyannote_community1","AliMeeting test, channel 1, 20, aligned references","DER %","20.3","DER %",ali["forced_alignment"],False,
        "same 20 predictions on separate forced-alignment annotations",path)
    path = CONFIRM/"community_ali_nist.json"
    paired("pyannote_community1","AliMeeting test, channel 1, independent scorer","DER %","20.3",
           read(path)["NIST_DER_percent"],"md-eval, independent Praat TextGrid reader, 20 recordings, full UEM",path)
    path = CONFIRM/"community_ali_repeat_comparison.json"
    repeated = read(path)
    if repeated["equal_meetings"] != 20 or repeated["orders"][0] != repeated["orders"][1][::-1]:
        raise ValueError("Expected a second reversed full AliMeeting acoustic run")
    paired("pyannote_community1","AliMeeting test, channel 1, reverse order in separate installation","DER %","20.3",
           repeated["DER_percent"]["publisher_TextGrid"],"identical speaker labels and boundaries on every recording",path)
    path = CONFIRM/"community_aishell_score.json"
    aishell = read(path)
    if len(aishell["meetings"]) != 20 or aishell["primary_reference"] != "publisher_RTTM":
        raise ValueError("Incomplete original AISHELL-4 test")
    for label, value in aishell["DER_percent"].items():
        row("pyannote_community1","AISHELL-4 test, 20 original eight-channel recordings, "+label,
            "DER %","11.7","DER %",value,label=="publisher_RTTM",
            "official downmix, full recording UEM, native pyannote.metrics; card UEM unconfirmed",path)
    path = CONFIRM/"community_aishell_nist.json"
    native = read(path)
    if set(native["sessions"]) != set(aishell["meetings"]) or native["score_sha256"] != sha256_file(CONFIRM/"community_aishell_score.json"):
        raise ValueError("Different AISHELL-4 per-recording scores")
    paired("pyannote_community1","AISHELL-4 test, 20, original RTTMs and independent NIST scorer","DER %","11.7",
           native["NIST_DER_percent"],"same fresh acoustic outputs, native md-eval, full duration, zero collar",path)
    path = CONFIRM/"community_aishell_acoustic_comparison.json"
    repeat = read(path)
    if repeat["equal_meetings"] != 20 or set(repeat["meetings"]) != set(aishell["meetings"]):
        raise ValueError("Incomplete acoustic repeat of the original AISHELL-4 test")
    paired("pyannote_community1","AISHELL-4 test, 20, reverse acoustic inference and original RTTMs","DER %","11.7",
           repeat["runs"][1]["NIST_DER_percent"],"separate installation, same GPU; publisher references, full-duration UEM; card UEM unresolved",path)
    path = BASE/"diarizen_v1_release_score.json"
    score = read(path)["summary"]
    paired("diarizen","v1, AMI SDM, 16, release batch 32","DER %","10.4",100*score["DER"],"original-wave inference and author's scorer",path)
    paired("diarizen","v1, AMI SDM, 16, release batch 32","MSCE speakers","0.38",score["MSCE"],"original-wave inference and author's scorer",path)
    path = CONFIRM/"diarizen_v2.json"
    paired("diarizen","v2, AMI SDM, 16","DER %","13.9",read(path)["dscore_DER_percent"],
           "nine-decimal RTTM, explicit UEM, zero collar and overlap retained",path)
    for folder, label in [("AMI_native_scorer", "release batch 32"), ("AMI_stored_repeat", "archived second run")]:
        path = CONFIRM/"diarizen_table_viii"/folder/"score.json"
        score = read(path)
        if score["recordings"] != 16 or len(score["hypotheses"]) != 16:
            raise ValueError("Incomplete DiariZen AMI comparison")
        paired("diarizen","v2 pruning Table VIII, full AMI SDM, "+label,"DER %","13.9",
               score["scores"]["release_implicit_uem"]["DER_percent"],
               "native RTTM precision and author's public dscore invocation; eight-domain macro incomplete",path)
    path = CONFIRM/"dicow-archived-score.json"
    paired("dicow","v3.3 turbo, AMI EMMA, 16","tcpWER %","18.6",100*read(path)["summary"]["tcpWER"]["estimate"],"independent scoring of stored decoding",path)
    path = CONFIRM/"dicow_mask_correction.json"
    corrected = read(path)
    paired("dicow","AMI EMMA, all 16 scored, both changed release-mask cases freshly decoded",
           "tcpWER %","18.6",corrected["totals"]["after"]["tcpWER_percent"],
           "frozen transcript reuse on 14 unchanged decoder inputs; all changed masks freshly decoded",path)
    for name,title,target in [("nemo-ami","AMI SDM, 16, 30.4s","11.14"),("nemo-nsf","NOTSOFAR single channel, 160, 30.4s","11.00"),
                              ("nemo_latency/ali-far_0.32/score","AliMeeting far, 20, 0.32s","11.60"),
                              ("nemo_latency/ali-far_0.64/score","AliMeeting far, 20, 0.64s","11.03")]:
        path = BASE/(name+".json")
        paired("nemotron3_diarization",title,"DER %",target,read(path)["dscore_DER_percent"],"official inference, dscore on full split",path)
    for latency, target in (("30.4","6.77"),("1.04","7.70"),("0.32","8.65")):
        path = BASE/f"nemo_latency/nsf-mhm_{latency}/score.json"
        row("nemotron3_diarization",f"NOTSOFAR MHM, 80 unique headset mixes, {latency}s, paper lists 160",
            "DER %",target,"DER %",read(path)["dscore_DER_percent"],False,
            "official weights on equal-gain headset mixes; publisher device multiplicity unverified",path)
    path = CONFIRM/"nemo_headset_3latencies.json"
    for latency, result in read(path)["results"].items():
        paired("nemotron3_diarization",f"AMI MHM, 16, {latency}s, batch 1","DER %",
               format(result["published_DER_percent"],".2f"),result["independent_DER_percent"],
               "full native BF16 inference; independently pooled per-meeting DER components",path)
    path = CONFIRM/"nemo_ali_near_card_and_paper.json"
    near = read(path)
    if len(near["verified_headset_mix"]) != 20 or set(near["results"]) != {"30.4","1.04","0.32"}:
        raise ValueError("Incomplete full AliMeeting Near latency comparison")
    for latency, result in near["results"].items():
        if set(result["sessions"]) != set(near["verified_headset_mix"]) or not result["native_count_metrics_match"]:
            raise ValueError("AliMeeting Near per-meeting or speaker-count result differs")
        for key, metric in (("DER_percent","DER %"),("SCA_percent","speaker count accuracy %"),("count_MAE","count MAE")):
            target = near["model_card"]["latency"][latency][key]
            paired("nemotron3_diarization",f"AliMeeting Near, 20 original headset mixtures, {latency}s, batch 1",
                   metric,format(target,".2f"),result["independent_"+key],
                   "Official native inference, integer PCM equality on every input sample, forced alignments, independent interval scorer",path)
    path = Path("results/reproduction/track_a/dover_paper.json")
    paired("dover_lap","AMI IHM, 16, published 3 RTTMs as input","DER %","20.5",read(path)["independent_dscore_pct"],"paper-era fusion; upstream outputs supplied",path)
    path = CONFIRM/"dover_table1_author/score.json"
    for name, result in read(path)["scores"].items():
        paired("dover_lap","Table 1 test, AMI IHM 16, "+name,"DER %",str(result["paper_DER_percent"]),
               result["dscore_DER_percent"],"paper-era component RTTM, direct native NIST and dscore; inputs supplied",path)
    path = CONFIRM/"dover_table1_local/score.json"
    for name, result in read(path)["scores"].items():
        paired("dover_lap","AMI IHM 16, local two-update RPN, "+name,"DER %",str(result["paper_DER_percent"]),
               result["dscore_DER_percent"],"from raw audio; fusion holds author VB and SC fixed; paper oracle SAD and count",path)
    path = CONFIRM/"dover_rpn_clean16/score.json"
    independent = read(path)
    if not independent["complete"] or len(independent["local_receipt_sha256"]) != 16:
        raise ValueError("Expected all independent RPN outputs")
    for name, target in (("local_rpn","25.5"),("local_fusion","20.5")):
        paired("dover_lap","AMI IHM 16, independent PyTorch 2.5.1 CPU "+name,"DER %",target,
               independent["scores"][name]["DER_percent"],"fresh acoustic inference, paper oracle count/SAD; local RPN trained for two updates",path)
    path = CONFIRM/"dover_rpn_first4/score.json"
    for label in ("author", "local"):
        row("dover_lap",f"AMI EN2002a–d, {label} RPN + author SC/VB; paper used 16 meetings",
            "DER %","20.5","DER %",read(path)["scores"][label+"_fusion"]["DER_percent"],False,
            "fresh paper-era fusion, fixed SC and VB; local RPN checkpoint has two native AMI updates",path)
    path = CONFIRM/"dover_overlap/comparison.json"
    paired("dover_lap","AMI IHM, 16, SC with LS-EEND estimated overlap","DER %","23.6",read(path)["conditions"]["estimated"]["dscore_percent"],"new acoustic SC input; overlap detector differs",path)
    path = CONFIRM/"clean_gss.json"
    paired("spatiospectral_diarization","LibriCSS, all 60, time-initialized GSS","cpWER %","6.53",100*read(path)["cpWER"],"isolated rescore of complete stored decoding",path)
    path = CONFIRM/"gss_reassignment_verified.json"
    framing = CONFIRM/"gss_framing_rerun/first_cpu_both_fresh.json"
    comparison = read(framing)
    for label in ("before","after"):
        row("spatiospectral_diarization","First LibriCSS meeting, matched CPU decoder, "+label+" GSS frame-rule change",
            "full-corpus cpWER %","6.53","meeting cpWER %",comparison[label]["cpWER_percent"],False,
            "fresh CPU recognition on both waveforms, one meeting, 1,782 reference words, independent word alignment",framing)
    cert = read(path)
    if len(cert["meetings"]) != 60 or cert["words"] != 107383:
        raise ValueError("Expected all frozen LibriCSS reference words")
    row("spatiospectral_diarization","LibriCSS 60, unchanged words and segments, scoring-only speaker reassignment",
        "cpWER %","6.53","lower bound on optimal reassigned cpWER %",100*cert["lower"]/cert["words"],False,
        "integer lower bound independently verified on reversed token streams; not an inference score",path)
    path = BASE/"spatial_der.json"
    spatial=read(path)
    pooled=spatial["summary"]["all"]["refined"]
    if pooled["recordings"]!=60:
        raise ValueError("Incomplete refined LibriCSS output")
    for key,metric,ref in (("DER","DER %","7.17"),("overlap_DER_global_mapping","overlap DER %","9.97")):
        paired("spatiospectral_diarization","LibriCSS, all 60, four-channel refined diarization",
               metric,ref,100*pooled[key]["estimate"],"pooled original meeting_info; overlap uses whole-recording mapping",path)
    for condition, target in (("0S", "5.87"), ("0L", "5.90")):
        path = CONFIRM/"libricss_blind_no_overlap"/(condition+".json")
        blind = read(path)
        if (blind["complete_published_condition"] != condition or blind["blind_inputs_verified"] != 10
                or len(blind["audited_repeats"]) != 10):
            raise ValueError(f"Blind LibriCSS condition {condition} is incomplete")
        paired("spatiospectral_diarization", f"LibriCSS {condition}, ten complete blind acoustic replays",
               "DER %", target, 100*blind["summary"][condition]["refined"]["DER"]["estimate"],
               "four noncentral microphones, empty reference arrays, original meeting_info, pooled speaker time", path)
    path = CONFIRM/"libriwasn_200_compact_ov40/score.json"
    wasn = read(path)
    condition = wasn["published_condition"]
    if (condition["condition"] != "OV40" or condition["meetings"] != 10 or wasn["complete"]
            or set(wasn["verified_inputs"]) != set(condition["per_recording_seconds"])
            or len(wasn["verified_inputs"]) != 10):
        raise ValueError("Incomplete LibriWASN Table 1 OV40 condition")
    paired("spatiospectral_diarization","LibriWASN 200 compact OV40, all ten Table 1 recordings",
           "DER %","6.89",wasn["results"]["all"]["full"]["DER_percent"],
           "four-channel blind cACGMM inference, original sample-index annotations and zero-collar dscore",path)
    path = CONFIRM/"libriwasn_compact_reference_clock_native.json"
    diagnostic = read(path)
    if diagnostic["paper_comparison_eligible"] or diagnostic["recording"] not in wasn["prediction_receipts"]:
        raise ValueError("Invalid single-recording LibriWASN timing diagnostic")
    for label, result in diagnostic["native_scores"].items():
        row("spatiospectral_diarization", f"LibriWASN 200 compact OV40 session 0, {label} reference clock",
            "", "", "DER %", result["DER_percent"], False,
            "fixed estimates, native NIST; the diagnostic time conversion uses a separate soundcard channel", path)
    path = CONFIRM/"ls_paper_test.json"
    paired("ls_eend","AMI IHM, 16, real-data test function","DER %","20.76",100*read(path)["scores"]["paper_test"]["DER"],"fresh inference and native full-test scorer",path)
    path = CONFIRM/"ls_2025_test.json"
    paired("ls_eend","AMI IHM, 16, publication-era PyTorch 1.13.0","DER %","20.76",
           100*read(path)["scores"]["paper_test"]["DER"],"independent installation and August 2025 test model; original 16 waveforms",path)
    path = CONFIRM/"ls_2025_dev.json"
    paired("ls_eend","AMI IHM development, 18, publication-era PyTorch 1.13.0","DER %","20.97",
           100*read(path)["scores"]["paper_test"]["DER"],"separate historical installation; 348011 frames from the original 18 development recordings",path)
    path = CONFIRM/"ls_2025_domains/score.json"
    row("ls_eend","DIHARD III LDC evaluation excerpt, 49.319 s","DER %","19.61","DER %",
        100*read(path)["ldc_evaluation_excerpt"]["scorer"]["DER"],False,"original domain weights; subset without challenge UEM",path)
    path = CONFIRM/"moss_score.json"
    score = read(path)["summary"]
    paired("moss_transcribe_diarize","AISHELL-4, 20","cpCER %","15.83",100*score["estimate"],"independent scoring of stored decoding",path)
    paired("moss_transcribe_diarize","AISHELL-4, 20","CER %","14.84",100*score["chronological_CER"]["estimate"],"independent scoring of stored decoding",path)
    for metric,pub in (("cpCER","15.83"),("CER","14.84")):
        paired("moss_transcribe_diarize","AISHELL-4, 20, author SGLang evaluation",metric+" %",pub,
               100*score["sglang_scorer_on_public_TextGrid"][metric]["estimate"],"author normalization applied to all stored decoding",path)
    path = CONFIRM/"spatex_all_repeats.json"
    for condition,score in read(path)["conditions"].items():
        paired("spatex",condition+", regenerated 500","reference-mic SI-SNRi dB",format(score["paper_db"],".2f"),
               score["original_reference_mic_si_snri_db"],"two GPU batches agree for each of 500 regenerated inputs; original draw unverified",path)
    path = CONFIRM/"spatex_extrapolation/matched_9mic_verified.json"
    row("spatex","matched 9 microphones, regenerated 500; paper pools 9 and 10 microphones",
        "reference-mic SI-SNRi dB","15.04","reference-mic SI-SNRi dB",read(path)["reference_mic_si_snri_db"],
        False,"original epoch-85 checkpoint, all 500 native per-scene scores independently pooled",path)
    for geometry, published in (("matched","15.04"), ("unmatched","15.98")):
        path = CONFIRM/"spatex_extrapolation"/(geometry+"_balanced.json")
        result = read(path)
        if not result["balanced_paper_cohort_count_met"] or result["samples"] != 1000:
            raise ValueError(f"Expected both complete {geometry} extrapolation cohorts")
        paired("spatex",f"{geometry} 9 and 10 microphones, regenerated 500 each","reference-mic SI-SNRi dB",published,
               result["reference_mic_si_snri_db"],"official epoch-85 inference; all 1000 scene scores pooled",path)
    path = CONFIRM/"spatex_extrapolation/matched_9mic_cpu_gpu.json"
    row("spatex","matched 9 microphones, separate CPU batch 2, all 500 recordings","reference-mic SI-SNRi dB",
        "15.04","reference-mic SI-SNRi dB",read(path)["cohorts"]["9"]["repeat"]["ref_mic_mean_db"],
        False,"paired to GPU batch 4 on the same scene hashes; paper score pools two microphone counts",path)
    path = BASE/"dixtral_qa_score.json"
    score = read(path)
    for tokenizer,result in score["rougeL"].items():
        paired("dixtral","NSF-QA summaries, 758, "+tokenizer,"ROUGE-L points","41.4",100*result,"full-summary rescore; other QA tasks separate",path)
    path = BASE/"dixtral_asr_score.json"
    paired("dixtral","ASR-only Table 2, AMI SDM, 16","cpWER %","19.8",100*read(path)["cpwer"],
           "complete ASR-only transcript rescore; QA judge is separate",path)
    path = CONFIRM/"spatialnet_table_vii/score.json"
    published = {"overlap_ratio_0.0_sil2.9_3.0":"5.5","overlap_ratio_0.0_sil0.1_0.5":"5.5",
                 **{f"overlap_ratio_{percent}.0_sil0.1_1.0":value for percent,value in [(10,"5.8"),(20,"6.7"),(30,"7.8"),(40,"8.6")]}}
    scores = read(path)["conditions"]
    if scores.keys()!=published.keys():
        raise ValueError("SpatialNet condition list changed")
    for condition,target in published.items():
        counts = scores[condition]
        paired("spatialnet",condition+"; Small, 10000 updates","WER %",target,100*counts["oracle_errors"]/counts["words"],
               "native Kaldi, complete 4479-utterance test, evaluation-only lower-WER selection (LibriCSS §3.3.2)",path)
        row("spatialnet",condition+"; Small, 10000 updates, energy selection","WER %",target,
            "energy-selected WER %",100*counts["energy_errors"]/counts["words"],False,
            "same two decoded streams, alternate selector independent of reference transcript",path)
    path = CONFIRM/"spatial_large_88_105_author_streams.json"
    large = read(path)
    if set(large["mixtures"]) != {str(i) for i in range(1,11)} or set(large["checkpoints"]) != {"88", "105"}:
        raise ValueError("Incomplete SpatialNet Large waveform comparison")
    for update, checkpoint in large["checkpoints"].items():
        agreement = mean(item["predictions"][update]["agreement"]["mean_abs_pearson"]
                         for item in large["mixtures"].values())
        row("spatialnet", f"Large, {update} updates, all ten publisher examples", "", "",
            "mean absolute Pearson r", agreement, False,
            "Two output streams matched to author estimates per recording; checkpoint SHA-256 "+checkpoint, path)
    path = CONFIRM/"phase_static_clean.json"
    score = read(path)["unweighted_split_mean"]
    for metric,pub,value in [("Acc@10 %","86.96",score["accuracy_pct"]),("conditional MAE deg","7.44",score["conditional_mae_degrees"])]:
        row("phasecoder","all 31 available static LOCATA recordings; paper used 30",metric,pub,metric,value,False,"fresh clean-environment inference",path)
    path = CONFIRM/"phase_rsl_80.json"
    rsl = read(path)
    if rsl["recordings"] != 80 or len(rsl["inputs"]) != 80:
        raise ValueError("Incomplete RSL test directory")
    for result in rsl["profiles"]:
        condition = "RSL2019 full 80 recordings; "+result["profile"]
        origin = "independent reverse-order Flax inference, WebRTC VAD; original author VAD and gain unverified"
        paired("phasecoder",condition,"Acc@10 %","82.31",100*result["signed_accuracy10"],origin,path)
        row("phasecoder",condition,"MAE deg","11.63","conditional MAE deg",result["signed_conditional_MAE_deg"],
            False,origin+"; undefined angle outputs excluded from this MAE",path)
    path = CONFIRM/"phase_rsl_reducers.json"
    for condition,scores in read(path)["conditions"].items():
        if not condition.endswith("/one_direction_from_vad"):
            continue
        for reducer in ("pooled","recording_macro"):
            score = scores[reducer]
            origin = "fixed one-source VAD-conditioned diagnostic, scoring registered before application"
            for name,metric,pub in [("acc10_percent","Acc@10 %","82.31"),("mae_degrees","MAE deg","11.63")]:
                row("phasecoder","RSL2019 80 recordings, "+condition+", "+reducer,metric,pub,metric,score[name],False,origin,path)
    path = CONFIRM/"array_trials_dispersion.json"
    row("arraydps","5 demos x 5 native trials; paper used 1332 x 5","SI-SDR dB","15.0","SI-SDR dB",read(path)["mean_si_sdr_db"],
        False,"new six-channel separation and independent SI-SDR",path)
    path = CONFIRM/"patse_steering_original/score.json"
    for arm,scores in read(path)["scores"].items():
        for key,metric in [("cpWER_percent","cpWER %"),("attributed_WER_percent","fixed-target WER %")]:
            row("patse","1 dialogue in 4 placements, "+arm,"WER %","14.0",metric,scores[key],False,
                "MeetEval rescore of 36 checked waveforms; pilot=28 updates, selected=77 rooms. Separator SHA-256: "+scores["separator_sha256"],path)
    path = CONFIRM/"patse_steering_77/score.json"
    for arm,scores in read(path)["scores"].items():
        for key, metric in [("cpWER_percent", "cpWER %"), ("attributed_WER_percent", "fixed-target WER %")]:
            row("patse","1 dialogue, 4 placements, 77-room separator, "+arm,"WER %","14.0",metric,scores[key],False,
                "24 independent float32 CPU decodes, four placements share one 383-word dialogue; calibrated steering comparison",path)
    for device in ("plaza", "rockfall"):
        path = CONFIRM/f"mca_rtm_{device}_comparison.json"
        measurement = read(path)
        for condition in ("before","after"):
            row("mca_dcf_ds",measurement["session"]+", "+measurement["recording"]+", "+condition+" local RTM; paper evaluated full cohort",
                "tcpWER %","17.86","tcpWER %",100*measurement["conditions"][condition]["separated"]["tcpWER"],False,
                "one device, local separator; organizer normalization and 5s collar",path)
    path = CONFIRM/"mca_student_plaza_comparison.json"
    for name, channels in [("before", 1), ("after", 7)]:
        condition = f"MTG_32000, mc_plaza_0, adapted student posterior from {channels} channel(s)"
        row("mca_dcf_ds",condition,"tcpWER %","17.86","tcpWER %",
            100*read(path)["conditions"][name]["separated"]["tcpWER"],False,
            "fresh device-specific separation and ASR, independently rescored against the same 1431 words",path)
    path = BASE/"vox_prior_hybrid/independent_count.json"
    counts = read(path)
    for label,target,key in [("exact count %","38","exact"),("count within one %","66","within_one")]:
        paired("beyond_der","Table VI, VoxConverse v0.3: 85 reference 5–8-speaker cases within full 232",label,target,
               100*counts[key]/counts["crowded_recordings"],"full raw-wave inference, local hybrid trained on NOTSOFAR, independent counting",path)
    path = CONFIRM/"beyond_64_nsf_reverse/score.json"
    score = read(path)
    for metric,target,measured in [("DER %","16.67",100*score["DER"]),("exact count %","41.6",100*score["exact"])]:
        row("beyond_der","NOTSOFAR 129; 64-scene 1024-update precursor, paper pooled crowded hybrid",metric,target,
            metric,measured,False,"full reverse-order raw inference, unchanged 0.5 thresholds, native md-eval parity",path)
    path = CONFIRM/"beyond_64_vox/score.json"
    vox = read(path)
    native = read(path.parent/"nist_native.json")
    if (len(vox["sessions"]) != 232 or vox["crowded"]["recordings"] != 85 or vox["at_most_eight"]["recordings"] != 171
            or not native["all_match_printed_precision"] or set(vox["sessions"]) != set(native["sessions"])
            or native["source_sha256"] != vox["predictions_sha256"]):
        raise ValueError("Incomplete native-scored VoxConverse precursor evaluation")
    for size, subset in [(232,vox),(171,vox["at_most_eight"]),(85,vox["crowded"])]:
        for metric, field in [("DER %","DER"),("exact count %","exact"),("count within one %","within_one")]:
            target = {"exact":"38","within_one":"66"}.get(field, "") if size==85 else ""
            row("beyond_der",f"VoxConverse official test, 1024-update pretraining only, {size} recordings",
                metric if target else "",target,metric,100*subset[field],False,
                "original waveforms, first-stop 0.5, NIST component parity; Table VI uses the final trained system",path)
    path = CONFIRM/"beyond_environment_comparison.json"
    repeat = read(path)
    row("beyond_der","NOTSOFAR 129, separate CPU installation, 1024-update local precursor",
        "DER %","16.67","DER %",repeat["DER_percent"][1],False,
        "full raw PyTorch 2.5.1 CPU inference and NIST scoring; paper used pooled crowded hybrid",path)
    path = CONFIRM/"beyond_vox_batch8/serial_comparison.json"
    development = read(path)
    if development["development_recordings"] != 41 or development["feature_and_label_hashes_equal"] != 196:
        raise ValueError("Expected both first-epoch fine-tunes on identical feature and label inputs")
    for entry in development["runs"]:
        row("beyond_der",f"VoxConverse registered dev 41 after 1 epoch from {entry['pretraining_updates']} updates",
            "", "", "DER %", entry["DER_percent"],False,
            "first-epoch developer-split validation, 155 train and no test examples; no published target",path)
    for domain_count in ("two","three"):
        path = CONFIRM/f"beyond_joint_{domain_count}_dev/score.json"
        joint = read(path)
        for corpus, entry in joint["by_corpus"].items():
            row("beyond_der",f"First epoch after {domain_count}-domain training, {corpus} development {entry['recordings']}",
                "", "", "DER %", entry["DER_percent"],False,
                f"local serial batch normalization, {joint['training']} train, {joint['updates']} updates",path)
        path = CONFIRM/f"beyond_joint_{domain_count}_dev/count_groups.json"
        crowded = read(path)["by_reference_count"]["5_to_8"]
        if crowded["recordings"] != 15:
            raise ValueError("Different crowded development roster")
        for metric in ("DER","JER"):
            row("beyond_der",f"Same 15 crowded VoxConverse development recordings, {domain_count}-domain epoch 1",
                "", "", metric+" %",crowded[metric+"_percent"],False,
                "estimated speaker count, reference speakers 5–8, zero collar, overlap scored",path)
    path = CONFIRM/"beyond_joint_two_epoch2.json"
    second = read(path)
    if (second["training"], second["updates"], second["all_domains"]["recordings"]) != (291, 74, 59):
        raise ValueError("Two-domain continuation differs from the registered training and validation split")
    for corpus, entry in {"pooled": second["all_domains"], **second["by_corpus"]}.items():
        row("beyond_der", f"Two-domain epoch 2, {corpus} development {entry['recordings']}",
            "", "", "DER %", entry["DER_percent"], False,
            "37 additional GPU optimizer updates, frozen training source from epoch 1, unchanged developer split", path)
    for directory, split, count in (("far", "test", 20), ("dev", "development", 8)):
        path = CONFIRM/f"beyond_64_ali_{directory}/score.json"
        score = read(path)
        native = read(path.parent/"nist_native.json")
        if (score["recordings"] != count or native["recordings"] != count
                or not native["all_match_printed_precision"] or native["source_sha256"] != score["predictions_sha256"]):
            raise ValueError(f"Incomplete native AliMeeting {split} evaluation")
        for metric, field in (("DER %", "DER"), ("exact count %", "exact")):
            row("beyond_der", f"AliMeeting Far full {split}, 1024-update precursor, {count} recordings",
                "", "", metric, 100*score[field], False,
                "original 8-channel mean and organizer annotations, zero collar, overlap included, fixed threshold", path)
    path = CONFIRM/"beyond_ramc_three_dev_reference_comparison.json"
    repeat = read(path)
    if (repeat["recordings"] != 19 or any(r["estimated"] != r["training_run_count"] for r in repeat["sessions"].values())):
        raise ValueError("Incomplete independent RAMC development replay")
    for label,entry in repeat["summary"].items():
        row("beyond_der","Three-domain epoch 1, complete RAMC dev, "+label,"","","DER %",entry["DER_percent"],
            False,"separate CPU implementation environment, reversed acoustic inference, original NIST scorer",path)
    path = CONFIRM/"beyond_ali_independent_environments.json"
    ali_repeat = read(path)
    if ali_repeat["recordings"] != 20 or len({r["torch"] for r in ali_repeat["registrations"]}) != 2:
        raise ValueError("Incomplete independent AliMeeting test")
    row("beyond_der", "AliMeeting far test, all 20, separate reverse-order installation", "", "", "DER %",
        ali_repeat["DER_percent"][1], False,
        "same local pretraining checkpoint, blind 8-channel mean, direct NIST verification, no 5–8 speaker meetings", path)
    path = CONFIRM/"beyond_vox_archived_environments.json"
    repeat = read(path)
    if repeat["recordings"] != 232 or repeat["changed_counts"] or repeat["changed_interval_sets"]:
        raise ValueError("VoxConverse repeat disagrees on recording coverage, counts or segments")
    row("beyond_der","VoxConverse full test, independent reverse run, 232 recordings","","","DER %",
        repeat["DER_percent"][1],False,"second installation, original recordings, archived predictions and NIST component check",path)
    path = CONFIRM/"beyond_joint_three_participants/score.json"
    participant_arm = read(path)
    for corpus, entry in participant_arm["by_corpus"].items():
        row("beyond_der",f"Three-domain participant-only training, epoch 1, {corpus} development {entry['recordings']}",
            "","","DER %",entry["DER_percent"],False,"fresh GPU optimization and complete development decoding",path)
    path = CONFIRM/"beyond_ramc_participants_dev_dual_scores.json"
    score = read(path)
    row("beyond_der","Three-domain participant-only training, RAMC development, 19 recordings","","","DER %",
        score["summary"]["participants"]["DER_percent"],False,"independent CPU acoustic replay, original NIST scorer, same participant references",path)
    path = CONFIRM/"beyond_ramc_1024/score.json"
    ramc = read(path)
    if (ramc["recordings"] != 43 or ramc["crowded"]["recordings"] != 0
            or not read(path.parent/"nist_native.json")["all_match_printed_precision"]):
        raise ValueError("Expected the complete independently scored non-crowded RAMC cohort")
    for metric,key,target in [("DER %","DER","16.67"), ("exact count %","exact","41.6")]:
        row("beyond_der","RAMC full official test 43, including unattributed event track",metric,target,metric,
            100*ramc[key],False,"fresh 1024-update precursor, original publisher RTTM; no crowded recordings",path)
    path = CONFIRM/"beyond_ramc_environments.json"
    repeated_ramc = read(path)
    if repeated_ramc["recordings"] != 43 or repeated_ramc["checkpoint_sha256"] != ramc["checkpoint_sha256"]:
        raise ValueError("The independent run must use the same RAMC roster and checkpoint")
    row("beyond_der","RAMC full test 43, reverse order, separate PyTorch 2.5.1 CPU",
        "DER %","16.67","DER %", repeated_ramc["DER_percent"][1],False,
        "full-context acoustic inference; NIST components compared by meeting; no crowded recordings",path)
    path = CONFIRM/"ramc_participant_effect.json"
    diagnostic = read(path)
    if (len(diagnostic["participant_only_sessions"]) != 43 or diagnostic["predictions_sha256"] != ramc["predictions_sha256"]):
        raise ValueError("The participant-reference comparison must use the same 43 predictions")
    row("beyond_der","RAMC full test 43, registered participant reference only","DER %","16.67","DER %",
        diagnostic["pooled"]["registered_participants_only"]["DER_percent"],False,
        "NIST rescore of identical predictions; diagnostic two-person annotation, no crowded recordings",path)
    if set(r["model"] for r in rows) != set(ledger) or len(ledger)!=16:
        raise ValueError("Every enrolled model must have an explicitly scoped result")
    with output.open("w",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("grades",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    export(args.grades,args.output)
