"""Export measured values for all 16 baselines with explicit score provenance and comparison scope."""
import argparse
import csv
import json
from decimal import Decimal
from pathlib import Path

from common.file_hash import sha256_file

BASE = Path("results/audit_16")
CONFIRM = BASE / "confirm_20261125"


def read(path):
    return json.loads(path.read_text())


def export(grades, output):
    ledger = read(grades)["Track_A"]
    rows = []
    def row(model, condition, paper_metric, published, observed_metric, measured, gap, source, evidence):
        verdict = ledger[model]
        rows.append(dict(model=model, condition=condition, published_metric=paper_metric, published=published,
                         measured_metric=observed_metric, measured=format(measured,".10g"),
                         measured_minus_published=(format(Decimal(str(measured))-Decimal(published),".8f")
                                                   if gap else ""),
                         measurement_origin=source, grade=verdict["grade"],
                         paper_comparison_eligible=verdict["paper_comparison_eligible"],
                         evidence=str(evidence), evidence_sha256=sha256_file(evidence),
                         unresolved=verdict["unresolved_paper_condition"]))
    def paired(model, condition, metric, target, value, source, path):
        row(model,condition,metric,target,metric,value,True,source,path)

    path = CONFIRM/"community.json"
    paired("pyannote_community1","AMI SDM, 16","DER %","19.9",read(path)["dscore_DER_percent"],"original-wave inference and full scoring",path)
    path = CONFIRM/"community_ihm_gpu.json"
    paired("pyannote_community1","AMI IHM mix, 16","DER %","17.0",100*read(path)["DER"],
           "fresh GPU inference in reverse meeting order; pyannote.metrics 4.1 zero collar, overlap scored",path)
    path = BASE/"diarizen_v1_release_score.json"
    score = read(path)["summary"]
    paired("diarizen","v1, AMI SDM, 16, release batch 32","DER %","10.4",100*score["DER"],"original-wave inference and author's scorer",path)
    paired("diarizen","v1, AMI SDM, 16, release batch 32","MSCE speakers","0.38",score["MSCE"],"original-wave inference and author's scorer",path)
    path = CONFIRM/"dicow-archived-score.json"
    paired("dicow","v3.3 turbo, AMI EMMA, 16","tcpWER %","18.6",100*read(path)["summary"]["tcpWER"]["estimate"],"independent scoring of stored decoding",path)
    for name,title,target in [("nemo-ami","AMI SDM, 16, 30.4s","11.14"),("nemo-nsf","NOTSOFAR single channel, 160, 30.4s","11.00"),
                              ("nemo_latency/ali-far_0.32/score","AliMeeting far, 20, 0.32s","11.60"),
                              ("nemo_latency/ali-far_0.64/score","AliMeeting far, 20, 0.64s","11.03")]:
        path = BASE/(name+".json")
        paired("nemotron3_diarization",title,"DER %",target,read(path)["dscore_DER_percent"],"official inference, dscore on full split",path)
    for latency, target in (("30.4","6.77"),("1.04","7.70")):
        path = BASE/f"nemo_latency/nsf-mhm_{latency}/score.json"
        row("nemotron3_diarization",f"NOTSOFAR MHM, 80 unique headset mixes, {latency}s, paper lists 160",
            "DER %",target,"DER %",read(path)["dscore_DER_percent"],False,
            "official weights on equal-gain headset mixes; publisher device multiplicity unverified",path)
    path = CONFIRM/"nemo_headset_3latencies.json"
    for latency, result in read(path)["results"].items():
        paired("nemotron3_diarization",f"AMI MHM, 16, {latency}s, batch 1","DER %",
               format(result["published_DER_percent"],".2f"),result["independent_DER_percent"],
               "full native BF16 inference; independently pooled per-meeting DER components",path)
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
    path = CONFIRM/"dover_rpn_first4/score.json"
    for label in ("author", "local"):
        row("dover_lap",f"AMI EN2002a–d, {label} RPN + author SC/VB; paper used 16 meetings",
            "DER %","20.5","DER %",read(path)["scores"][label+"_fusion"]["DER_percent"],False,
            "fresh paper-era fusion, fixed SC and VB; local RPN checkpoint has two native AMI updates",path)
    path = CONFIRM/"dover_overlap/comparison.json"
    paired("dover_lap","AMI IHM, 16, SC with LS-EEND estimated overlap","DER %","23.6",read(path)["conditions"]["estimated"]["dscore_percent"],"new acoustic SC input; overlap detector differs",path)
    path = CONFIRM/"clean_gss.json"
    paired("spatiospectral_diarization","LibriCSS, all 60, time-initialized GSS","cpWER %","6.53",100*read(path)["cpWER"],"isolated rescore of complete stored decoding",path)
    path = CONFIRM/"ls_paper_test.json"
    paired("ls_eend","AMI IHM, 16, real-data test function","DER %","20.76",100*read(path)["scores"]["paper_test"]["DER"],"fresh inference and native full-test scorer",path)
    path = CONFIRM/"moss_score.json"
    score = read(path)["summary"]
    paired("moss_transcribe_diarize","AISHELL-4, 20","cpCER %","15.83",100*score["estimate"],"independent scoring of stored decoding",path)
    paired("moss_transcribe_diarize","AISHELL-4, 20","CER %","14.84",100*score["chronological_CER"]["estimate"],"independent scoring of stored decoding",path)
    path = CONFIRM/"spatex_all_repeats.json"
    for condition,score in read(path)["conditions"].items():
        paired("spatex",condition+", regenerated 500","reference-mic SI-SNRi dB",format(score["paper_db"],".2f"),
               score["original_reference_mic_si_snri_db"],"two GPU batches agree for each of 500 regenerated inputs; original draw unverified",path)
    path = CONFIRM/"spatex_extrapolation/matched_9mic_verified.json"
    row("spatex","matched 9 microphones, regenerated 500; paper pools 9 and 10 microphones",
        "reference-mic SI-SNRi dB","15.04","reference-mic SI-SNRi dB",read(path)["reference_mic_si_snri_db"],
        False,"original epoch-85 checkpoint, all 500 native per-scene scores independently pooled",path)
    path = BASE/"dixtral_qa_score.json"
    score = read(path)
    for tokenizer,result in score["rougeL"].items():
        paired("dixtral","NSF-QA summaries, 758, "+tokenizer,"ROUGE-L points","41.4",100*result,"full-summary rescore; other QA tasks separate",path)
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
    path = BASE/"patse_recorded/lexical_summary.json"
    row("patse","1 dialogue in 4 placements, 77-room local checkpoint","WER %","14.0","cpWER %",100*read(path)["actions"]["geometry"]["cpWER"],
        False,"local training and new four-placement decoding",path)
    path = CONFIRM/"mca_rtm_plaza_comparison.json"
    row("mca_dcf_ds","MTG_32000, mc_plaza_0, local RTM; paper evaluated full cohort","tcpWER %","17.86","tcpWER %",
        100*read(path)["conditions"]["after"]["separated"]["tcpWER"],False,"one device, local separator; organizer normalization and 5s collar",path)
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
    path = CONFIRM/"beyond_environment_comparison.json"
    repeat = read(path)
    row("beyond_der","NOTSOFAR 129, separate CPU installation, 1024-update local precursor",
        "DER %","16.67","DER %",repeat["DER_percent"][1],False,
        "full raw PyTorch 2.5.1 CPU inference and NIST scoring; paper used pooled crowded hybrid",path)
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
