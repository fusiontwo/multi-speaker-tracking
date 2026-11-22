"""Build the six-model qualification report from the four finalized measurement ledgers."""
import csv
import json
from pathlib import Path
import numpy as np
import pandas as pd
from evaluation.io import digest,read_jsonl
from experiments.figures import ci
from scripts.reports import Report
from scripts.serial_experiments import save

R=Path('results/metrics/four_model_validation')
TABLE=Path('results/tables')
P=R/'patse';B=R/'beyond';A=R/'arraydps';F=R/'phasecoder'
AXES=['Architecture Fidelity','Checkpoint Validity','End-to-End Inference','Quantitative Performance','Reproducibility']
def read(p):return json.loads(Path(p).read_text())
def pct(x):return f'{100*x:.2f}%'
def evidence(r,paths):
    for p in map(Path,paths):
        if not p.is_file():raise FileNotFoundError(p)
    r.md.append(' · '.join(f'[{Path(p).name}](../../{p})' for p in paths)+'\n')

def array_intervals(protocol,summary):
    cases=[read(A/f'case_{i:02d}'/'score.json') for i in range(len(protocol['cases']))]
    rows=[]
    for ds,sub in summary.items():
        group=[r for r in cases if r['dataset']==ds]
        parents=sorted({r['group'] for r in group})
        for a in ('oracle','estimated'):
            v=np.array([[sum(r['scores'][a]['score']['errors']-r['scores']['raw']['score']['errors'] for r in group if r['group']==p),
                sum(r['scores']['raw']['score']['length'] for r in group if r['group']==p)] for p in parents])
            rng=np.random.default_rng(2026);sample=v[rng.integers(len(v),size=(4000,len(v)))].sum(axis=1)
            lo,hi=np.quantile(sample[:,0]/sample[:,1],[.025,.975]);delta=v[:,0].sum()/v[:,1].sum()
            assert abs(delta-(sub['policies'][a]['cpWER']-sub['policies']['raw']['cpWER']))<1e-12
            rows.append(dict(dataset=ds,action=a,groups=len(parents),crops=len(group),words=int(v[:,1].sum()),change_vs_raw=delta,ci_low=lo,ci_high=hi))
    pd.DataFrame(rows).to_csv(TABLE/'four_array_paired_intervals.csv',index=False)
    return rows

def main():
    from scripts.verify_four_model_measurements import main as validate_measurements
    validate_measurements()
    frozen=read(R/'main_freeze.json')
    for path,checksum in frozen['files'].items():
        if digest(path)!=checksum:raise ValueError('Changed frozen main evidence '+path)
    oldlist=list(csv.DictReader(open(TABLE/'paper_baseline_qualification.csv')))
    base=read(B/'decoupled/summary.json');hybrid=read(B/'summary.json')
    bn=read(B/'averaging/dev.json');bnwin=bn['selected_population_bn']
    extra=read(B/'averaging/followup.json') if bnwin else None
    selection=read(P/'selected.json');pt=read(P/'test.json')['groups'];loc=read(P/'transfer/locata.json')['results']['eval']
    asr=read(P/'transfer/asr.json');ar=read(A/'summary.json');pair_ci=array_intervals(read(A/'protocol.json'),ar)
    phase=read(F/'summary.json');ss=read(A/'aligned_source_summary.json')
    statuses=[
        (['PASS']*5,'A','Seven-channel enhancement for ASR at supplied LibriCSS utterance boundaries.',oldlist[0]['paper_difference_and_limit']),
        (['PARTIAL','PASS','PASS','PASS','PASS'],'A','One array and common estimated RTTM in real NOTSOFAR meeting transcription.',oldlist[1]['paper_difference_and_limit']),
        (['PARTIAL','PASS','PASS','PASS','PASS'],'B','Given a measured target direction, compare extraction against the same reference and raw microphone.','Local supervised reconstruction. Original spatial widths, target decoder, exact silence masks and stitching conventions are unpublished.'),
        (['PARTIAL','PARTIAL','PASS','PASS','PASS'],'C','Named local attractor-training and counting diagnostic.','Paper initialization and matched full fine-tuning data unavailable. Speaker counting frequently collapses. Historical NOTSOFAR test served earlier debugging.'),
        (['PASS','PASS','PASS','PARTIAL','PASS'],'B','Official geometry-conditioned embedding and localization heads.','Official physical elevation mapping and original training-level calibration are unresolved. NOTSOFAR speaker-ID transfer has a distinct label space.'),
        (['PARTIAL','PASS','PASS','PASS','PASS'],'B','Conditional separation in matched overlap excerpts with specified count policy and compute.','Original prior and distributed executable. Its effective FCP guidance and diffusion hyperparameters differ from the paper. Crop boundaries are supplied.')]
    order=[0,1,2,5,3,4]
    checkpoints=[oldlist[0]['checkpoint'],oldlist[1]['checkpoint'],selection['weight'],str(Path('checkpoints/beyond_der_local_hybrid_alpha2/averaged.pt')),oldlist[3]['checkpoint'],oldlist[4]['checkpoint']]
    scores=[oldlist[i]['actual_evaluation'] for i in (0,1)]+[
        f"12 held-out rooms, 30/30 multi-speaker outputs match requested identity. Recorded LOCATA eSTOI {loc['raw'][0]:.3f} to {loc['selected'][0]:.3f}.",
        f"Decoupled NOTSOFAR DER {pct(base['decoupled_historical']['DER'])}. Dev-fixed hybrid DER {pct(hybrid['historical_test']['dev_fixed']['DER'])} there and {pct(hybrid['independent_locata']['dev_fixed']['DER'])} on independent LOCATA.",
        f"All 664 LOCATA frame embeddings and all head outputs match the stored official forward. Single-active native Acc@10 {pct(phase['azimuth_Acc10_including_abstentions'])}.",
        'Known-count cpWER on 18 crops per dataset: '+', '.join(ds+' '+pct(v['policies']['raw']['cpWER'])+' to '+pct(v['policies']['oracle']['cpWER']) for ds,v in ar.items())+'.']
    configs=['results/metrics/paper_qualification/spatialnet/plan.json','results/metrics/paper_qualification/mca/cohort.json',str(P/'plan.json'),'baselines/beyond_der/train_alpha2_config.json','configs/phasecoder_locata.json',str(A/'protocol.json')]
    recipes=[oldlist[i]['reproduce_from_project_root'] for i in (0,1)]+['bash scripts/four_model_validation.sh patse; then patse-recorded and patse-asr','bash scripts/four_model_validation.sh beyond; then beyond-diagnostics and beyond-averaging','bash scripts/four_model_validation.sh phasecoder','bash scripts/four_model_validation.sh array; then array-source-images']
    files=[oldlist[i]['evidence'] for i in (0,1)]+[str(P/'test.json'),str(B/'summary.json'),str(F/'summary.json'),str(A/'summary.json')]
    rows=[]
    for j,(original,(judgments,role,task,limit)) in enumerate(zip(order,statuses,strict=True)):
        model=oldlist[original]['model'];ck=checkpoints[j]
        if j==3:model='Beyond DER, local TA (decoupled control and speaker-weighted hybrid)'
        h=phase['checkpoint'] if j==4 else digest(ck)
        rows.append(dict(model=model,grade=role,**dict(zip(AXES,judgments)),task=task,result=scores[j],checkpoint=ck,checkpoint_sha256=h,
            config_or_frozen_run=configs[j],reproduce=recipes[j],evidence=files[j],paper_difference=limit))
    specs=['spatialnet','mca_dcf_ds','patse','beyond_der','phasecoder','arraydps']
    proof=[
        ['docs/specs/spatialnet.md','results/metrics/spatialnet_full_source_recovery/epoch_001.json','results/metrics/paper_qualification/spatialnet/test/paired.jsonl',files[0],configs[0]],
        ['docs/specs/mca_dcf_ds.md','results/metrics/baseline_qualification/mca_spatial_repair/summary.json','results/metrics/paper_qualification/mca/MTG_32339.json',files[1],configs[1]],
        ['docs/specs/patse.md',P/'selected.json',P/'transfer/locata_targets.csv',P/'targets.jsonl',P/'source_cache.json'],
        ['docs/specs/beyond_der.md',B/'decoupled/summary.json',B/'independent_locata/task1_recording1/prediction.json',B/'summary.json',B/'protocol.json'],
        ['docs/specs/phasecoder.md',F/'summary.json',F/'frames.jsonl',F/'summary.json','experiments/four_phase_validation.py'],
        ['docs/specs/arraydps.md',A/'protocol.json',A/'case_00/separator/run.json',A/'summary.json','experiments/four_array_validation.py']]
    axisrows=[]
    for i,x in enumerate(rows):
        for k,f in zip(AXES,proof[i],strict=True):
            axisrows.append(dict(model=x['model'],axis=k,judgment=x[k],task=x['task'],evidence=str(f),evidence_sha256=digest(f)))
        x['equation_map']='docs/specs/'+specs[i]+'.md'
        x['axis_evidence']='results/tables/final_six_axis_evidence.csv'
    pd.DataFrame(axisrows).to_csv(TABLE/'final_six_axis_evidence.csv',index=False)
    pd.DataFrame(rows).to_csv(TABLE/'final_six_baseline_qualification.csv',index=False)
    r=Report('final_six_baseline_qualification','Six-baseline qualification for local multi-speaker comparisons',stable_output=True)
    r.p('Two frozen systems support primary comparisons. Three additional systems support narrower, task-matched experiments. The local Beyond DER training remains a limited reproduction. The unit of comparison, ground-truth inputs and checkpoint are specified below.')
    r.table(['Model','Role','Arch.','Weights','E2E','Metrics','Repeat'],[[x['model'].split(' (')[0][:30],x['grade'],*[x[k] for k in AXES]] for x in rows],[120,39,60,63,56,74,81])
    r.p('PASS applies to the stated comparison and released or locally trained artifact. Quantitative PASS means a valid measurement with named supervision and denominator. PARTIAL records a material restriction. BLOCKED is used for a specific unavailable measurement, such as calibrated elevation error. The weights column separately assesses fitness for the stated task.')
    evidence(r,[TABLE/'final_six_baseline_qualification.csv',TABLE/'final_six_axis_evidence.csv',R/'main_freeze.json',R/'independent_rescore.json'])
    r.h('Frozen main systems')
    for x in rows[:2]:r.p(x['model']+'. '+x['result']+' '+x['paper_difference'])
    r.p('The 10,000-update SpatialNet primary result uses an energy-based stream choice. The 20.50% transcript-selected test WER is an oracle. The local MCA study shares estimated RTTM intervals, the physical array, Whisper Large-v3 and the scorer across the two arms.')
    evidence(r,[files[0],files[1],TABLE/'paper_baseline_qualification.csv'])
    r.h('PATSE target extraction')
    hist=selection['history'];measured=[read(p) for p in P.glob('*_training.json')]
    r.p(f"The local TIGER-initialized model applies MCFF, all ordered microphone-pair IPD and DOA phase similarity, band-wise attention, FiLM and a single-target complex mask. The supervision pairs each 60 s mixture with its reverberant target image at microphone zero, the renderer direction and an activity mask including the finite RIR tail. Speech/noise checksums and a common gain preserve the scale and clock. Eqs. 12–14 use alpha 0.005 and Adam at 0.0005.")
    r.p(f"The optimizer resumed at update 2,152. All {len(measured)} new training rooms and {sum(x['n'] for x in measured)} updates took {sum(x['seconds'] for x in measured)/60:.1f} measured minutes including room preparation and optimization. Six disjoint development rooms determined selection. Loss at 0, 6, 12 and 18 extra rooms was "+', '.join(f"{x['dev_loss']:.3f}" for x in hist)+'. The first block won at 2,323 updates, after 77 cumulative training rooms. Two subsequent blocks failed to improve development loss.')
    d=pd.DataFrame(read_jsonl(P/'targets.jsonl'));pstats=[]
    for k,z in d.groupby('speakers'):
        z=z.copy();z['gain']=z.output-z.raw;z['e_gain']=z.output_estoi-z.raw_estoi
        m,lo,hi=ci(z,'gain','room');e,el,eh=ci(z,'e_gain','room')
        pstats.append(dict(speakers=k,rooms=z.room.nunique(),targets=len(z),raw=z.raw.mean(),selected=z.output.mean(),gain=m,ci_low=lo,ci_high=hi,raw_estoi=z.raw_estoi.mean(),selected_estoi=z.output_estoi.mean(),estoi_gain=e,estoi_ci_low=el,estoi_ci_high=eh,identity_hits=z.best_matches_requested.sum()))
    pd.DataFrame(pstats).to_csv(TABLE/'four_patse_target_scores.csv',index=False)
    r.table(['Speakers','Rooms / targets','SI-SDR, raw / output (dB)','Gain [95% room interval] (dB)','eSTOI raw / output','Target hits'],[[str(x['speakers']),f"{x['rooms']} / {x['targets']}",f"{x['raw']:.2f} / {x['selected']:.2f}",f"{x['gain']:+.2f} [{x['ci_low']:+.2f}, {x['ci_high']:+.2f}]",f"{x['raw_estoi']:.3f} / {x['selected_estoi']:.3f}",f"{x['identity_hits']}/{x['targets']}"] for x in pstats])
    r.p('All two- and three-source outputs were assigned by the input DOA before inference. Each was closest to its requested source by SI-SDR. The single-source identity check is trivial. Its observed loss in SI-SDR and intelligibility is material. Six single-source controls reuse the two-speaker room geometries. The twelve multi-speaker rooms contain nine distinct test speakers. Their speakers, source utterance checksums and DNS assets were withheld from this local training and validation. An upstream TIGER pretraining speaker overlap cannot be excluded.')
    r.p(f"At fixed oracle target times and DOAs, the earliest complete event for each of 30 target instances yielded {asr['scores']['raw']['length']} reference words in 12 rooms. Raw and extracted target WERs were {pct(asr['scores']['raw']['WER'])} and {pct(asr['scores']['target']['WER'])}. I/D/S were 116/106/534 and 15/32/106 with the same English Whisper Large-v3-turbo, CPU int8 and beam size five. This measures target transcription on prepared simulated segments.")
    r.p(f"The independent recorded LOCATA weights comparison used fixed microphone order, measured direction, and the earlier per-source delay for all 39 evaluation targets in 13 recordings. Mean eSTOI was {loc['raw'][0]:.3f} raw, {loc['room71'][0]:.3f} at room 71 and {loc['selected'][0]:.3f} at the selected room 77. The paired gain over raw was {loc['gain'][0]:+.3f} [{loc['gain'][1]:+.3f}, {loc['gain'][2]:+.3f}]. The selected model scored {loc['gain_vs_71'][0]:+.3f} against room 71. Preserve both weights and report the development-selected model. The paper describes a 50 h simulated training set and 6 h of validation. Local optimization exposed 89 distinct one-minute training rooms in total. The official number of passes, exact decoder widths, training order, silence segmentation and stitching implementation remain unconfirmed. The inspected demo repository contained 16 WAVs, HTML and one image.")
    evidence(r,[P/'selected.json',P/'supervision.json',P/'plan.json',P/'targets.jsonl',P/'transfer/asr_rows.json',P/'transfer/locata_targets.csv',R/'patse_demo_repository.json','docs/specs/patse.md'])
    r.h('Beyond DER diagnosis')
    r.p('The implementation uses a six-block 256-wide Conformer, four attention heads, a 1024-wide feed-forward layer, conditioned Transformer queries or an LSTM EDA, and nine attractor slots. Eqs. 2–9 cover attractor normalization, Hungarian activity matching, first-stop counting, existence-gated BCE, empty-slot regularization, the 0.5 hybrid weight and per-speaker active/silent balance. The gate operates only during training. The per-recording matching domain and Kaldi frontend are local implementation choices.')
    def display(name,z):return [name,str(z['recordings']),*[pct(z[k]) for k in ('DER','MI','FA','CF','JER')],f"{z['first_stop_count_mae']:.2f}"]
    panel=[display('Decoupled, historical NOTSOFAR',base['decoupled_historical']),display('Hybrid, historical NOTSOFAR',hybrid['historical_test']['dev_fixed']),
           display('Decoupled, LOCATA eval',base['decoupled_independent']),display('Hybrid, LOCATA eval',hybrid['independent_locata']['dev_fixed'])]
    if bnwin:panel.extend([display('Hybrid + train BN, NOTSOFAR',extra['historical_notsofar']),display('Hybrid + train BN, LOCATA',extra['previously_evaluated_locata'])])
    r.table(['Profile','N','DER','Miss','FA','Conf.','JER','Count MAE'],panel,[120,27,49,53,49,52,58,85])
    r.p('Interval DER pools speaker-seconds, includes overlap, and uses zero collar and one assignment per meeting. JER averages over reference speakers. Count MAE uses the existence head before activity pruning. The previously examined NOTSOFAR release test has 129 meetings and 29,777 annotated turns. The frozen original and hybrid configurations also ran on all 26 previously unused LOCATA task1/2 evaluation recordings with source-specific native array VAD. LOCATA is a short static-array transfer condition.')
    r.p(f"The original decoupled raw posterior cache reproduced archived DER within {base['old_absolute_der_difference']:.2g}. The largest duration residual was {base['decoupled_historical']['max_clock_residual_s']*1000:.3f} ms. At 0.5 on this model, miss was 93.53% and DER 95.35%. Development calibration to 0.25 lowered miss to 16.79% but left 34.88% confusion. Allowing a fresh ground-truth assignment every five seconds lowers confusion to {pct(base['decoupled_historical']['confusion_5s_oracle_fraction'])} at the same activity decisions. This diagnoses the cost of sustaining speaker identity. The 5 s assignment is unavailable at inference.")
    r.p('On the same 129 sessions the decoupled model always estimated six speakers, and the hybrid always estimated eight. Annotated test counts span three through seven. All 36 development meetings had five through seven speakers. In the 24 archived waveform/timeline views the native threshold frequently suppressed all tracks. In MTG_32333 the calibrated output covers both alternating reference voices with one long identity. MTG_32021 also illustrates the loss of a concurrent reference voice. These outcomes coexist with correct clock and permutation checks.')
    edapath=Path('results/metrics/beyond_der_local/eda_baseline/notsofar/metrics.jsonl')
    eda=read_jsonl(edapath)
    eda_der=sum(z['miss_seconds']+z['false_alarm_seconds']+z['confusion_seconds'] for z in eda)/sum(z['reference_speaker_seconds'] for z in eda)
    r.p(f"The LSTM EDA control also has an independently trained local 150-epoch checkpoint and archived full-session inference. At its native threshold it yielded {pct(eda_der)} DER over {len(eda)} NOTSOFAR meetings. The proposed speaker-weighted hybrid and the averaging diagnosis above use Transformer attractors.")
    evidence(r,[edapath,'baselines/beyond_der/train_eda_baseline_config.json'])
    r.p('The actual speaker-weighted alpha=2 hybrid used a separately trained alpha=1 initialization and its own 150-epoch run. Dev selected 0.475 for activity with existence fixed at 0.5. Its historical NOTSOFAR DER increased from 70.44% at the native 0.5 activity threshold to 73.94% at the Dev choice. The native result and the frozen Dev result are both retained.')
    r.p('A numerical defect in the training-only gate caused infinite float32 gradients at simultaneous logits of 100 and zero gradients at 120. Computing the log complement stably gives the expected silent-cell gradient 1/6 and existence gradient 1/3 in the balanced alpha=2 regression up to logits of 1,000. Existing weights were scored through their original inference graph. This stress case does not establish the cause of the real-session errors.')
    r.table(['Hybrid checkpoint diagnostic','Native Dev DER','Best Dev DER','Activity threshold','First-stop counts (count: meetings)'],[[k,pct(v['native_threshold_der']),pct(v['der']),str(v['threshold']),str(v['count_histogram'])] for k,v in bn['controls'].items()])
    r.p('For the batch-normalization diagnosis, sixteen running-mean and variance buffers were recalculated sequentially on the original 128 training recordings. All learned parameters were kept fixed. The same 36 Dev recordings selected the activity threshold independently for each profile. The single epoch is the original validation winner before averaging. '+('The registered development criterion admitted the recalibrated average for a follow-up. Both follow-up test domains had already been seen and require confirmation in another cohort.' if bnwin else 'The recalibrated average did not improve the registered Dev objective. Its test branch was therefore omitted.'))
    logs=[read_jsonl(Path('checkpoints')/('beyond_der_local_'+n)/'training.jsonl') for n in ('baseline','hybrid_alpha1','hybrid_alpha2')]
    r.p('Local supervised training used 56 MCoRec and 72 NOTSOFAR training meetings. Logged 150-epoch runtimes for decoupled, alpha=1 and alpha=2 were '+', '.join(f"{sum(z['seconds'] for z in l)/3600:.2f} h" for l in logs)+'. The original backbone was pretrained on 800,000 mixtures or about 80,000 h, followed by multi-corpus supervision. The existing native pilot has eight pretraining scenes and three optimizer steps. The 128 local training recordings span about 13 h of annotated audio. Neither the author initialization nor the full matched fine-tuning corpus was available. No full-pretraining time estimate can be validated from three pilot steps.')
    evidence(r,[B/'decoupled/summary.json',B/'summary.json',B/'averaging/dev.json',B/'averaging/moments.json','results/figures/beyond_activity_review/index.json','docs/specs/beyond_der.md'])
    r.h('ArrayDPS official prior')
    r.p('The registered cohort comprises two isolated overlapping transcript pairs per LibriCSS test parent, and one four-second grid excerpt from each of 18 NOTSOFAR test meetings. Complete LibriCSS utterances and NOTSOFAR word midpoints supply references. Both datasets use matched 8 kHz bandwidth, microphones 0/1/2 and the same CPU Whisper Large-v3-turbo settings as the earlier ArrayDPS comparison. cpWER optimizes one speaker permutation per excerpt at scoring. It imposes no cross-excerpt identity constraint. Reference text and permutation never select a separated stream.')
    tab=[]
    for ds,group in ar.items():
        for action,v in group['policies'].items():
            tab.append([ds+' / '+action,str(v['length']),pct(v['cpWER']),f"{v['insertions']}/{v['deletions']}/{v['substitutions']}",f"{v['separation_RTF']:.2f}",f"{v['warm_processing_RTF']:.2f}",f"{v['peak_sampler_GPU_bytes']/2**30:.2f}"])
    r.table(['Dataset / action','Words','cpWER','I / D / S','Separator RTF','Warm total RTF','Sampler GiB'],tab,[103,41,59,84,62,75,69])
    for ds,v in ar.items():
        hist=v['estimated_count_histogram'];z=next(x for x in pair_ci if x['dataset']==ds and x['action']=='oracle')
        r.p(f"{ds} contributed {v['crops']} crops, {v['groups']} independent meeting groups and {v['duration']:.2f} seconds. With known count, the change in cpWER over raw was {100*z['change_vs_raw']:+.2f} percentage points, with paired 95% group-bootstrap interval [{100*z['ci_low']:+.2f}, {100*z['ci_high']:+.2f}]. The acoustic MDL estimator predicted zero/one/two sources in {hist[0]}/{hist[1]}/{hist[2]} cases. The entire cohort was selected for reference two-speaker overlap. That selection precludes a population counting-accuracy claim.")
    r.p('The non-oracle count uses a three-channel short-time covariance eigenvalue MDL estimate. A zero estimate returns no stream, one passes microphone zero, and two invokes the same deterministic sampler. Identical actions reuse the sampled waveform and charge the full measured cost. Warm processing RTF combines measured sampler preprocessing, sampling, refitting, source-count estimation when needed and ASR. It excludes checkpoint loading, common crop I/O, final disk writes and the shared crop conversion outside the timers. Per-run model load times are retained separately. These are conditional crop comparisons and do not evaluate detection of overlap in a continuous recording.')
    r.p('The published prior and blind FCP/IVA posterior run 400 steps with one fixed sample. Published executable settings use sigma_min 1e-4, churn 5, hop 128 and reference guidance 0.3. Appendix settings are 1e-6, 30, 64 and 1.3. The original five-trial mixture-likelihood comparison is preserved separately. The native real arrays lack aligned isolated microphone images. The five archived simulator crops do provide direct-plus-early target images.')
    r.table(['Native simulator mics','Targets','Raw / output SI-SDR (dB)','Raw / output upstream SDR (dB)','Raw / output waveform SDR (dB)'],[[k,str(ss['targets']),*[f"{v['raw'][m]:.2f} / {v['separated'][m]:.2f}" for m in ('SI_SDR','upstream_SDR','waveform_SDR')]] for k,v in ss['summary'].items()])
    r.p('The simulator ledger covers 13 target instances from three scenes. The released SDR utility fits a scale to the reference. Waveform SDR here is the unfiltered, scale-dependent energy ratio. The same SI-SDR assignment is reused for all three metrics.')
    evidence(r,[A/'protocol.json',A/'summary.json',A/'aligned_source_summary.json',TABLE/'four_array_paired_intervals.csv','docs/specs/arraydps.md'])
    r.h('PhaseCoder official encoder and localization')
    r.p(f"The reusable JAX encoder restored all {phase['leaves']} arrays with exact name/shape matching. On {phase['frames']} complete windows from {phase['recordings']} real LOCATA evaluation recordings, all three probability heads and the 256-dimensional embeddings matched the archived original forward pass. The maximum absolute difference was {max(phase['archived_forward_max_abs_error'].values()):.2g}. A direct official notebook-length {phase['colab_waveform_samples']}-sample forward and a different batch partition also agreed within the recorded tolerances. The paper-duration profile uses 4,000 samples at 16 kHz. The input order is measured microphones 0–7 with measured coordinates in metres and synchronous resampling.")
    r.p(f"With original amplitude and official Colab decoding, {phase['azimuth_finite']} of {phase['single_active']} single-active LOCATA frames yielded an angle. Acc@10 including abstention was {pct(phase['azimuth_Acc10_including_abstentions'])}, with {phase['azimuth_conditional_MAE_deg']:.2f} degree conditional MAE. The distance head gave a physical bin in {phase['distance_finite']} frames, with {phase['distance_conditional_MAE_m']:.2f} m conditional MAE. The elevation head returned 18 class probabilities, including {phase['elevation_bin_histogram'].get('17',0)} no-source predictions. Physical elevation error is BLOCKED pending the trained bin-to-angle convention.")
    r.p('An earlier exploratory LOCATA profile with shared peak gain and a signed bin decoder scored 362/459 speech frames within ten degrees, including multi-source frames with closest-source association. Its denominator, gain and decoder differ from the single-active official-notebook audit. In the separate NOTSOFAR identity transfer, frozen embeddings scored 52.52% against 53.21% for IPD on 12,778 probes across 129 meetings. These identify the scope of the auxiliary feature comparison.')
    evidence(r,[F/'summary.json',F/'frames.jsonl','results/metrics/phasecoder_locata_transfer/analysis/summary.json','results/metrics/phasecoder_full_probe/summary.json','baselines/phasecoder/README.md'])
    r.h('Reproducing the comparisons')
    r.p('Run from the project root. The shared entry point scripts/four_model_validation.sh has individual stages for the four measured models. Exact prior commands for both frozen main systems, all six checkpoints and the local restrictions appear in the qualification CSV. The inherited Git source and the active environment manifests are archived alongside the delivery receipt. Each per-case ArrayDPS command and native sampler receipt is retained alongside its score. The PATSE source inventory preserves otherwise volatile FLAC and DNS data with SHA-256 checks.')
    r.table(['Stage','Commands after bash scripts/four_model_validation.sh'],[['PATSE','patse, patse-recorded, patse-asr (sequential)'],['Beyond DER','beyond, beyond-diagnostics, beyond-averaging'],['ArrayDPS','array and array-source-images'],['PhaseCoder','phasecoder'],['Verification','test and report']],[125,368])
    evidence(r,[TABLE/'final_six_baseline_qualification.csv','scripts/four_model_validation.sh',P/'source_cache.json','results/logs/four_model_full_tests.log','docs/paper_baseline_qualification.md'])
    r.finish()
if __name__=='__main__':main()
