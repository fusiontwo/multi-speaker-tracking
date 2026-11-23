"""Build the six-method PDF and qualification table from checked execution artifacts."""
import csv
import gzip
import json
from pathlib import Path
import platform
import subprocess
from statistics import mean
from collections import Counter
from xml.sax.saxutils import escape

from reportlab.platypus import PageBreak,Paragraph
from evaluation.io import digest,read_jsonl
from scripts.reports import Report,styles
from scripts.independent_audit_sources import PAPERS, TABLE

M=Path('results/metrics');A=M/'independent_audit'
QT=Path('results/tables/independent_qualification.csv')
PDF=Path('results/observations/independent_reproducibility_audit.pdf')
CHANGES=Path('results/tables/independent_corrections.csv')
def read(path):return json.loads(Path(path).read_text())
def pc(x):return f'{100*x:.2f}%'
def avg(rows,key):return mean(row[key] for row in rows)
def ids(row):return row['I']+row['D']+row['S']
def page(r,title):r.flow.append(PageBreak());r.h(title)
def link(r,label,url):
    r.flow.append(Paragraph(f'<link href="{escape(url)}" color="#215576">{escape(label)}</link>',styles['Normal']))
    r.md.append(f'[{label}]({url})\n')
def proof(r,files):r.p('Execution evidence under results/metrics/independent_audit/  •  '+'   •   '.join(files))

WEIGHTS={
'SpatialNet':'results/metrics/spatialnet_full_source_recovery/epoch_001.pt',
'MCA-DCF-DS':'results/metrics/baseline_qualification/mca_spatial_repair/selected.pt',
'PATSE':'results/metrics/four_model_validation/patse/rooms_77.pt',
'Beyond DER':'checkpoints/beyond_der_local_baseline/averaged.pt',
'PhaseCoder':'vendor/phasecoder/checkpoints/v1',
'ArrayDPS':'checkpoints/arraydps/model_ckpt.pt'}
CONFIGS={
'SpatialNet':'results/metrics/spatialnet_full_source_recovery/protocol.json',
'MCA-DCF-DS':'results/metrics/baseline_qualification/mca_spatial_repair/protocol.json',
'PATSE':'results/metrics/four_model_validation/patse/plan.json',
'Beyond DER':'baselines/beyond_der/train_baseline_config.json',
'PhaseCoder':'vendor/phasecoder/phasecoder_jax/model_hparams.py',
'ArrayDPS':'vendor/arraydps/conf/conf_libritts_unet1d_attention_8k.yaml'}
VALID='VALID LOCAL REPRODUCTION'
QUAL={
'SpatialNet':(VALID,'Upstream SpatialNet blocks and wrapper agree','Forward, input gradients and training loss verified','Frozen 10k model improves excerpt WER','Local supervised schedule and simulated RIR choices','Main • seven-channel supplied-excerpt ASR','spatial'),
'MCA-DCF-DS':(VALID,'MC branch mapped to SC precursor and paper','18 conformer layers, masks, SCM, MVDR and WAV traced','Paired tcpWER improves on four held-out meetings','Full adaptive MCA blocked by absent author RTM/teacher lineage','Main • estimated-RTTM MC branch only','mca'),
'PATSE':(VALID,'Official TIGER plus paper-based MCFF, DOA and FiLM','Phase convention, loss gradient and target identity verified','Independently effective on 2/3-talker oracle-DOA rooms','Target decoder, training recipe and final weights local','Conditional • known-DOA target extraction','patse'),
'Beyond DER':('BLOCKED BY MISSING RESOURCES','TA/EDA, ordered count and gated equations implemented','Independent PIT, gradients and physical batch check','Frozen local weights fail count and long-term identity','Author shared initialization and benchmark-equivalent training missing','Diagnostic • exclude from author-performance comparison','beyond'),
'PhaseCoder':(VALID,'Release geometry ordering differs from per-mic patch interpretation','Strict official weights, five intermediate blocks and four outputs verified','Calibrated azimuth verified on controlled and recorded inputs','Original train label encoder and exact benchmark protocol unavailable','Component • released embeddings and calibrated azimuth','phase'),
'ArrayDPS':(VALID,'Release sampler differs from printed settings','Official EMA, conditional scores and final waveforms agree','Positive separation in three controlled scenes, adverse meeting ASR','No full SMS-WSJ arrays or five-trial corpus reproduction','Conditional • count-informed separation at 8 kHz','array')}

def main():
    cli=read(A/'arraydps/scene0/release_cli.json')
    assert cli['score_digests_match'] and cli['reference_image_max_abs']==0
    phscore=read(A/'phasecoder/physical_tasks.json')
    sp=read(A/'spatial_test.json'); assert sp['utterances']==4479 and len(sp['batch_files'])==40
    assert all(digest(A/'spatialnet'/name)==value for name,value in sp['batch_files'].items())
    b=read(A/'beyond.json');bn=read(A/'beyond_batch_fix.json')
    phase=read(A/'phasecoder/results.json');arr=read(A/'arraydps/scores_v3.json')
    legacy_arr=read(A/'arraydps/scores.json')
    paired=read(A/'arraydps/meetings/paired.json')
    assert len(paired['cases'])==36 and paired['all_raw_identical']
    prior_check=read(A/'arraydps/scene0/release_pair.json')
    pat=read(A/'patse.json');eq=read(A/'spatial_equations.json');par=read(A/'spatial_parity.json')
    q=read(A/'real_rescores.json'); mc=read(A/'mca/mask_diagnosis.json')
    acceptance=read(A/'mca_sanity/identity_stitched/transfer/summary.json')
    oldsp=read(M/'paper_qualification/spatialnet/test/scores.json')['cohorts']
    for k,v in [('selected','10000_energy'),('oracle','10000_oracle'),('raw','raw')]:
        assert abs(ids(sp['metrics'][k])/sp['words']-oldsp['release']['metrics'][v]['WER'])<1e-12
    sha={n:(phase['weights'] if n=='PhaseCoder' else digest(v)) for n,v in WEIGHTS.items()}
    assert sha['SpatialNet']==par['weight'] and sha['MCA-DCF-DS']==mc['weights'] and sha['PATSE']==pat['weight'] and sha['Beyond DER']==b['weights']['baseline']
    evidence={'SpatialNet':'spatial_test.json','MCA-DCF-DS':'mca/mask_diagnosis.json','PATSE':'patse.json',
              'Beyond DER':'beyond.json','PhaseCoder':'phasecoder/results.json','ArrayDPS':'arraydps/scores_v3.json'}
    rows=[]
    for n,(status,arch,impl,model,paper,use,cmd) in QUAL.items():
        rows.append(dict(model=n,verdict=status,architecture_correctness=arch,implementation_correctness=impl,
            model_validity=model,paper_reproduction=paper,comparison=use,checkpoint=WEIGHTS[n],sha256=sha[n],config=CONFIGS[n],
            rerun='bash scripts/independent_audit.sh '+cmd,primary=PAPERS[n][1],evidence=str(A/evidence[n])))
    with QT.open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    fixes=[
        ('Beyond DER','PIT sequence on existence logits',bn['tuple_before'],f'tuple accepted, list delta {bn["list_delta"]}',
         'Original training supplied lists. Frozen checkpoint scores were unaffected.','beyond_batch_fix.json'),
        ('Beyond DER','Paper profile minibatch semantics',f'{bn["legacy"]["BN_updates"]} BN updates, max gradient error {bn["legacy"]["gradient_max_abs"]:.5g}',
         f'{bn["corrected"]["BN_updates"]} BN update, max gradient error {bn["corrected"]["gradient_max_abs"]:.5g}',
         'Compared to one native physical batch. The in-memory capacity test and matched held-out DER are reported separately.','beyond_batch_fix.json / beyond_capacity.json'),
        ('PhaseCoder','Coordinate ownership of release tokens',f'{phase["parity"]["patch_geometry_index_disagreements"]}/{phase["parity"]["total"]} mismatched',
         'One coordinate per input microphone in optional paper_frame_major mode.',
         'Preserve released layout in official-weight baseline. Replacing it reduced accuracy on held-out synthetic bearings and previously exposed LOCATA recordings.',
         'phasecoder/results.json'),
        ('ArrayDPS','Release CLI prior parameter graph',f'{prior_check["legacy"]["matching_scores"]}/11 hashes, max waveform error {prior_check["legacy"]["reference_image_max_abs"]:.6f}',
         f'11/11 hashes, max waveform error {cli["reference_image_max_abs"]}',
         'Restored default release graph. Historical results remain available under the legacy profile.',
         'arraydps/scene0/release_pair.json')]
    for ds in ('libricss','notsofar'):
        before=paired['legacy'][ds]['policies']['oracle'];after=paired['corrected'][ds]['policies']['oracle']
        fixes.append(('ArrayDPS',f'{ds} cpWER, known source count',pc(before['cpWER']),pc(after['cpWER']),
                     f'18 paired crops, {after["length"]} words, identical fixed ASR','arraydps/meetings/paired.json'))
    with CHANGES.open('w') as f:
        writer=csv.writer(f);writer.writerow(['model','change_or_measurement','before','after','scope','audit_evidence'])
        writer.writerows(fixes)
    r=Report('independent_reproducibility_audit','Independent reproducibility audit',stable_output=True)
    r.p('Six multi-speaker baselines • Ubuntu / RTX 5080 • 23 November 2026')
    r.p('Use SpatialNet for seven-channel LibriCSS excerpt recognition and the local MC-DCF-DS branch for meeting recognition with estimated RTTM. PATSE and ArrayDPS support extraction or separation under explicit conditioning. PhaseCoder supports a spatial-feature or localization comparison. The frozen Beyond DER weights cannot support a comparison to the published counting method.')
    r.table(['Method','Final verdict','Scope of quantitative comparison'],[[n,v[0],v[5]] for n,v in QUAL.items()],[86,174,233])
    r.h('How to read the evidence',2)
    r.p('Architecture measures correspondence of operations. Implementation checks tensors, gradients or execution paths. Model validity requires task-grounded outcomes. Paper reproduction also requires compatible initialization, data, training and scoring. None of the six meets the last requirement for a full-paper verdict.')
    r.p('Fresh waveform inference, rescores of frozen hypotheses and inherited training evidence are distinguished on each page. No large training run was started. A new physical render provides unseen geometry evidence. Repeated scoring of an exposed corpus retains its original exposure status.')
    r.p('The companion independent_qualification.csv records all four axes, weight hashes, configurations and commands. independent_paper_to_code.csv contains exact definitions and line numbers. primary_sources.json records the PDF hashes and the checked-out vendor revisions.')
    page(r,'Beyond DER | Counting and identity')
    link(r,'Samarakoon and Zhu • Eqs. 1–9 and experimental setup',PAPERS['Beyond DER'][1])
    r.p('The frozen decoupled TA used a 23-bin, 25 ms / 10 ms frontend, six Conformers, a three-layer TA decoder, and nine ordered queries. Zero-based first-stop uses existence probability ≤0.5, including the paper’s fallback N when all nine exceed the threshold. No sorting or cap at six is present. EDA uses a separate sequential LSTM attractor.')
    for name in ('baseline','hybrid_alpha2','eda_baseline'):
        rr=[x for x in b['synthetic'] if x['name']==name];assert [x['K'] for x in rr]==list(range(1,9))
        r.p(f'{name} • full synthetic scenes with reference counts 1 through 8 yielded '+', '.join(str(x['first_stop']) for x in rr)+'. One waveform per roster limits count-specific inference.')
    rr=q['beyond'];den=sum(x['reference_speaker_seconds'] for x in rr)
    vals=[sum(x[k] for x in rr)/den for k in ('miss_seconds','false_alarm_seconds','confusion_seconds')]
    r.p(f'Archived 129 NOTSOFAR test posteriors rescored at the development activity threshold 0.25. DER {pc(sum(vals))}, miss {pc(vals[0])}, false alarm {pc(vals[1])}, confusion {pc(vals[2])}. All 129 counts were six. The 0.25 threshold changes activity decisions only. The 67.83% figure belongs to the decoupled local checkpoint.')
    windows=b['real'];cden=sum(x['full_global']['ref'] for x in windows)
    r.table(['Fresh 15 s masks on 12 meetings','Miss','False alarm','Confusion'],[[name,*[pc(sum(x[key][k] for x in windows)/cden) for k in ('miss','fa','confusion')]] for key,name in [('full_global','Full input, session assignment'),('full_local_oracle','Same emissions, window oracle ID'),('short_local_oracle','Re-infer crop, window oracle ID')]],[230,85,86,92])
    r.p(f'{len(windows)} nonoverlapping windows, {cden/100:.2f} reference speaker-seconds. Each 11th session in sorted exposed test IDs contributed its complete 15 s windows. UEM and labels were held fixed. Every cropped inference still emitted six. Window matching uses truth and measures changing identity assignment. Increased false alarms on cropped inference preclude a claim that short windows solve diarization.')
    r.p(f'Independent exhaustive assignment and literal float64 gated BCE gave a hybrid loss discrepancy of {b["equations"]["hybrid_abs_error"]:.2g} and gradient differences under 5e-17. An arbitrary permutation tuple previously raised IndexError on the 1-D existence head. Lists were already used by production training. Canonicalizing the slot sequence corrected the failure.')
    proof(r,['beyond.json','beyond_batch_fix.json','beyond_capacity.json','real_rescores.json'])
    page(r,'Beyond DER | Training-path correction')
    r.p('The paper specifies batch size eight. Its precise padding and BN policy is unpublished. The original local paper_finetune entry point updated BatchNorm on each recording, then accumulated its gradient. The corrected paper mode aggregates valid frames across the minibatch, keeps attention and speaker assignment recording-local, and averages per-recording losses before one backward call. The archived local run remains replayable using its original revision.')
    r.table(['Controlled full-size model, batch of three','Native','Serial legacy','Physical fix'],[
        ['BatchNorm counter increments','1',bn['legacy']['BN_updates'],bn['corrected']['BN_updates']],
        ['Hybrid loss',f'{bn["native_loss"]:.7f}',f'{bn["serial_loss"]:.7f}',f'{bn["physical_loss"]:.7f}'],
        ['Maximum parameter-gradient difference','0',f'{bn["legacy"]["gradient_max_abs"]:.3g}',f'{bn["corrected"]["gradient_max_abs"]:.3g}']],[200,86,103,104])
    r.p('This mechanism check uses three 61-frame tensors and disables dropout. The previous matched 12-epoch comparison on 128 local training sessions and 61 development sessions already tested the training effect. At activity/existence 0.5, serial versus physical BN gave test DER 70.23% versus 86.13%, and JER 85.09% versus 71.30%. The corrected gradient semantics do not establish improved held-out DER. Those paired weights are separate from the decoupled 67.83% system.')
    cap=read(A/'beyond_capacity.json')
    for name, run in cap['results'].items():
        end=run['scores'][-1]
        results=', '.join(f'{row["count"]} ({pc(row["DER"])})' for row in end['clips'])
        r.p(f'In-memory positive control • {name.upper()}, {end["step"]} updates on the same three known 32 s examples. True counts were 1, 2, 4. Final count (DER) in order: {results}. These scores measure memorization using the corrected minibatch path.')
    r.p('The paper used a shared pretrained backbone from 800,000 simulated 1–8-speaker mixtures and 150-epoch fine-tuning with Adam at 1e−5. The local initialization and meeting distribution differ. The same TA design emits other counts on synthetic speech and the hybrid checkpoint varies its counts. The repeated six is a property of the frozen local weights and inputs. The relative causal contributions of training distribution, initialization and BN to that bias remain unidentified.')
    r.p('Implementation choices include first-reference-count PIT candidates, tied first-stop ordering, convolution padding, and frontend details. Speaker balancing in Eq. 9 has no published rule for empty positive or negative sets. The decoupled objective can be evaluated on an always-active speaker independently of that reduction. No author checkpoint or exact training-label generator was independently verified.')
    slots=b['session_slots']
    r.p(f'Across the 12 fresh full meetings, existence probability of slot index 5 ranged from {min(x["existence"][5] for x in slots):.3f} to {max(x["existence"][5] for x in slots):.3f}. Slot 6 ranged from {min(x["existence"][6] for x in slots):.3f} to {max(x["existence"][6] for x in slots):.3f}. The 0.5 stop was stable across these inputs.')
    r.p('Historical controlled training evidence is in results/metrics/method_reliability/beyond/eval_serial and eval_physical. The original decoupled, local hybrid and EDA hashes appear in beyond.json. No test-threshold search or new training epoch was used in this audit.')
    page(r,'SpatialNet | From released PCM to WER')
    link(r,'Quan and Li • official SpatialNet implementation', 'https://github.com/Audio-WestlakeU/NBSS')
    r.p('A strictly loaded 10,000-update local checkpoint was compared with the verbatim forward method from the pinned upstream trainer. Inputs included a known random seven-channel signal and native LibriCSS audio. Encoder, two frequency convolutions, full-band transform, narrow-band self-attention, temporal FFN, residual block outputs, decoder, waveform and input gradient agreed exactly across all eight blocks.')
    r.p(f'The independent two-permutation source-aggregated distortion loss agreed to {par["measured"]["training_loss"]["pit_value_abs"]:.2g}. The trainer uses the official LibriCSS mixer via the streaming transport. Historical fixed-seed 1/2/3-speaker mixer parity is recorded in spatialnet_full_source_recovery/input_validation.json. No mixer training batch or optimizer run was repeated here.')
    r.table(['LibriCSS test • 96,585 words','I','D','S','WER'],[[name,*[sp['metrics'][k][v] for v in ('I','D','S')],pc(ids(sp['metrics'][k])/sp['words'])] for k,name in [('raw','Reference microphone'),('selected','10k waveform-energy choice'),('oracle','10k transcript choice')]], [197,65,65,65,101])
    r.p('All 4,479 original test excerpts (nine parent sessions) were reopened, authenticated, separated and decoded with the frozen BLSTM/Kaldi recognizer. Both fresh PCM digests, waveform-energy decisions and ASR word sequences matched the archived batch records for every excerpt. Raw hypotheses were rescored from their archive. The reference was first read at scoring. The inference API consumes excerpts with release-provided boundaries, as opposed to deriving an endpoint from the meeting.')
    subset=oldsp['source_disjoint_outside_216']
    r.p(f'Parent sessions are development/test disjoint. Some LibriSpeech utterance identities recur across playback sessions and an earlier raw/1,000-update evaluation processed the test set and 216 excerpts had also been scored at 2,100 updates. The stricter cohort has {subset["utterances"]:,} excerpts and {subset["words"]:,} words. Its 10k energy WER is {pc(subset["metrics"]["10000_energy"]["WER"])}. Raw development determined LM weight 15 and word insertion penalty 0.5. The 2,100-update energy WER on the original release split was {pc(oldsp["release"]["metrics"]["2100_energy"]["WER"])} (inherited).')
    r.p('The paper-specific final weights and task YAML were unavailable. Local settings include 16 kHz, 512-point STFT, per-frequency normalization, paper-ordered frequency/time kernels [3,5], local RIR choices and one epoch. The released default kernel order differs. Only the local checkpoint under this declared task is qualified.')
    proof(r,['spatial_parity.json','spatial_test.json','spatialnet/*.json'])
    page(r,'MCA-DCF-DS | Executed MC branch')
    link(r,'Niu et al. • Fig. 1 and Eqs. 1–16',PAPERS['MCA-DCF-DS'][1])
    r.p('Reference-channel spectral clustering provides estimated enrollment. The trained NSD-MS2S branch supplies activity. Four broadcast activity masks, one normalized reference magnitude and six signed IPDs feed the transferred 18-layer Conformer. Speech and noise masks feed WTA, SCM and MVDR. Window outputs are stitched by speaker identity and recognized within estimated RTTM. The frozen checkpoint contains the NSD and MC states.')
    r.p(f'Independent Eq. 6 construction feeding the public SC precursor with the same local weights gave max absolute differences {eq["MCA"]["speech"]:.3g} (speech masks) and {eq["MCA"]["noise"]:.3g} (noise mask). In a fresh MTG_32000 replay, {mc["windows"]} windows contained {mc["time_frequency_cells"]:,} TF cells. Noise won {pc(mc["noise_winner_cells"]/mc["time_frequency_cells"])}. No window collapsed to four identical SCMs, weights or STFTs. All four emitted WAV sample arrays and the NSD segment digest matched the archived recording.')
    r.p('In a fresh fixed-identity synthetic acceptance run, SI-SDR gains for 1, 2 and 4 talkers were '+', '.join(f'{acceptance["conditions"][str(k)]["mean_gain_db"]:+.2f} dB' for k in (1,2,4))+'. These are controlled acceptance cases, not estimates across meetings.')
    mr=q['mca'];meetings=sorted({x['session'] for x in mr})
    tab=[]
    for sid in meetings:
        pair=[next(v for v in mr if v['stage']==k and v['session']==sid) for k in ('raw','separated')]
        tab.append([sid,pair[0]['words'],*[pc(sum(x['edits'][k] for k in ('insertions','deletions','substitutions'))/x['words']) for x in pair]])
    r.table(['Prespecified held-out meeting','Words','Raw tcpWER','Separated tcpWER'],tab,[179,75,110,129])
    r.p('Four meetings, 5,194 words. Official meeteval with 5 s collar on frozen organizer Whisper Large-v3 words yields 1,963 → 1,517 errors (37.79% → 29.21%). Insertions 854 → 703, deletions 602 → 549, substitutions 507 → 265. All 669 estimated crops shared identical speaker IDs and integer boundaries across the two conditions. This is a fresh score of the four saved ASR runs. MTG_32000 was used for the separate waveform-identity test.')
    r.p('Independent RTM initialization and the publication’s teacher/student chain cannot be traced into the selected weight. Training provenance points to the SC-derived MC transfer, simulated training crops, joint BCE/mask MAE and an explicit supervised noise term. SI-SSD, cACGMM, synthetic adaptation, KD and cross-channel NSD fusion have separate code paths. Reporting these tcpWER numbers as a score of the complete adaptive author system would misidentify the model.')
    proof(r,['mca/mask_diagnosis.json','mca_sanity/identity_stitched/transfer/summary.json','spatial_equations.json','real_rescores.json'])
    page(r,'PATSE | Does the requested direction select the speaker?')
    link(r,'PATSE • method, activity-aware loss and training data',PAPERS['PATSE'][1])
    r.p('The local model uses official pretrained TIGER blocks. It adds four-channel MCFF, pairwise IPD and phase shifts relative to the target DOA, per-band temporal spatial encoding, feature-wise scale/shift and a complex target decoder at microphone zero. The public TIGER separator and the corresponding trained local submodule at the same weights gave identical outputs. Six directed-pair phase checks differed by at most 1.8e−15 rad, and the active/silent loss gradient agreed to 1.2e−16.')
    rr=pat['rooms'];tab=[]
    for k in (1,2,3):
        sub=[x for x in rr if x['count']==k];raw=avg(sub,'raw');enh=mean(x['cross'][x['index']] for x in sub)
        tab.append([k,len(sub),f'{raw:.2f}',f'{enh:.2f}',f'{enh-raw:+.2f}',sum(x['correct'] for x in sub)])
    r.table(['Sources','Targets','Raw SI-SDR','Target SI-SDR','Gain (dB)','ID matches'],tab,[66,64,90,98,88,87])
    r.p('Each direction was changed on the identical mixture. The requested stream beat all competing clean references for 30/30 multi-talker targets in twelve held-out one-minute rooms. Reference images, silence masks and source coordinates came from the same rendering plan. Single-source controls reused six two-speaker rooms with only the first source rendered.')
    single=[x for x in rr if x['count']==1];lost=[x for x in single if x['cross'][0]<x['raw']]
    r.p(f'All six single-speaker correlation peaks were at zero samples within ±5 ms. The three rooms with high raw SI-SDR ({min(x["raw"] for x in lost):.1f}–{max(x["raw"] for x in lost):.1f} dB) lost quality while the three lower-SI-SDR controls improved. In each losing room the residual energy on active samples increased relative to the projected target. Across all six, mean normalized silent residual fell from {mean(x["raw_residual"]["silent"] for x in single):.4f} to {mean(x["output_residual"]["silent"] for x in single):.4f}. This locates the trade-off in the emitted waveform. It does not identify which trained module caused the distortion.')
    real=pat['locata']
    r.p(f'Fresh LOCATA eval_recording1 at four requested directions gave mean eSTOI {avg(real,"raw_estoi_archived"):.3f} → {avg(real,"replayed_estoi"):.3f} ({sum(x["replayed_estoi"]>x["raw_estoi_archived"] for x in real)}/4 improved). Archived raw scores use the same aligned playback reference. The earlier full 13-recording, 39-target evaluation gave 0.183 → 0.245. This uses known target directions and a proxy playback alignment.')
    r.p('The paper describes 50 h training and 6 h validation and TIGER-Large pretraining. The local checkpoint selected at 2,323 updates is a supervised reconstruction. Per-band attention design, MCFF kernels, decoder gating, amplitude convention and long-recording seams include local choices. No author PATSE checkpoint or complete numerical reference was verified.')
    proof(r,['patse.json','spatial_equations.json'])
    page(r,'PhaseCoder | Code parity versus physical localization')
    link(r,'Dementyev et al. • published encoder and localization evaluation',PAPERS['PhaseCoder'][1])
    r.p('The loader checks every published OCDBT name, shape and dtype. The local extractor and the directly instrumented official forward agreed exactly at STFT magnitude/phase, geometry, projection, five transformer blocks and the heads before the export JIT. Official eager versus exported JIT maximum absolute error was 1.15e−5 on embeddings and below 1.1e−9 on any head probability. Finite-head output and physical direction accuracy have separate evidence.')
    restore=read(A/'phasecoder/native_restore.json')
    assert restore['weight_max_abs']==0 and restore['four_outputs_max_abs']==[0.]*4
    r.p(f'The untouched author Orbax loader failed on the bare release tree with this installed Orbax version. A temporary schema-only overlay restored its pytree metadata from the published model type. All array data were read from the original release store. The native loader and the local reader then agreed on all {restore["leaves"]} state arrays and four exported outputs exactly.')
    p=phase['parity'];r.p(f'Identifier tracing revealed a release-level mismatch. A token at flat index t×C+c contains microphone c. The forward repeats each microphone position T times, so it attaches the position at floor((t×C+c)/T). With {p["frames"]} frames and {p["channels"]} microphones, {p["patch_geometry_index_disagreements"]}/{p["total"]} assignments differ from the corresponding audio channel. paper_frame_major repeats the microphone sequence once per frame. The default retains the release operation and original weights.')
    tab=[]
    for dataset,tag in [('New direct-path render','synthetic'),('LOCATA eval, alternating six mics','data_external')]:
        row=[dataset]
        for mode in ('rows','frame_major'):
            group=[x for x in phase[mode] if x['group'].startswith(tag)]
            correct=sum(x['azimuth_error'] is not None and x['azimuth_error']<=10 for x in group)
            row.append(f'{correct}/{len(group)} ({pc(correct/len(group))})')
        tab.append(row)
    r.table(['Azimuth within 10°','Release order','Corrected index, same weights'],tab,[197,132,164])
    r.p('The signed map −180°+10°k, with no-source bin 37, was fixed from earlier independent direct-path calibration. All channels share a gain of 0.9/peak. The new analytic test used two different speech sources, eight new azimuths, two elevations, two distances and a noncoplanar array. LOCATA task 1 used all available 13 evaluation recordings and alternating channel indices 0,2,4,6,8,10. These recording identities had been exposed in earlier analyses. Ground truth only entered scoring. Abstentions count as errors.')
    r.p('The earlier eight-channel colab mapping k×360/37 scored 0/270 single-active LOCATA frames. With the signed map the earlier raw and common-gain results were 31/270 and 235/270. A new six-channel result cannot be interpreted as a change on those same 270 frames. The source-index correction worsens predictions with released weights. Whether the authors trained with the same layout remains unknown.')
    r.p('Table 1 reports LOCATA Acc@10 of 86.96% for PhaseCoder-6M in its own protocol. The complete original supervised discretizer, scoring boundaries and protocol equivalence are unavailable. Elevation and distance bins are returned and recorded, with abstention classes 17 and 12. Elevation bin centres lack independent physical verification. Speaker-ID transfer is a separate task.')
    rs=phscore['rsl']['common_peak'];dist=next(x for x in phscore['distance'] if x['group']=='data_external' and x['mode']=='rows')
    r.p(f'Original-task RSL transfer from saved release bins, {rs["recordings"]} recordings and {rs["frames"]:,} active frames. The calibrated map scored {rs["signed"]:,} within 10°, versus {rs["notebook"]} with the notebook map. On the fresh LOCATA channel profile, conditional distance MAE under the notebook display centres was {dist["conditional_MAE_m"]:.2f} m on {dist["finite"]}/{dist["frames"]} frames. The labels in the saved distributions are not a confirmed author training discretizer.')
    proof(r,['phasecoder/results.json','phasecoder/physical_tasks.json','phasecoder/native_restore.json','phasecoder/protocol.sha256'])
    page(r,'ArrayDPS | Separation, reconstruction and recognition')
    link(r,'Xu et al. • Table 1, Algorithm 2, Appendices C and E',PAPERS['ArrayDPS'][1])
    r.p('Three new 4 s two-talker rooms used first/third/fifth microphones of a rotated six-microphone ring of radius 0.1 m. Dry speech, geometry, common gain, 8 kHz sample clock, sensor noise and source images were registered. Known mic-zero early+late images were scored at fixed alignment. Locally available LibriSpeech replaced WSJ material in this diagnostic. The simple rectangular image-source renderer and one fixed posterior draw per room differ from the SMS-WSJ generator and five-trial paper evaluation.')
    tab=[]
    for k,label,data,fit in [('mixture','Ref. microphone',arr,None),('iva','IVA initialization',arr,'initial_fit'),
                             ('posterior','Prior graph v2',legacy_arr,'final_fit'),('posterior','Release graph v3',arr,'final_fit')]:
        tab.append([label,f'{mean(s["si_sdr"] for v in data for s in v[k]["scores"]):.2f}',
            f'{mean(s for v in data for s in v[k]["bss_eval_sdr_db"]):.2f}',
            f'{mean(v[fit]["array_reconstruction_snr"] for v in data):.2f}' if fit else '—'])
    r.table(['Method • 3 scenes / 6 targets','PIT SI-SDR (dB)','PIT SDR¹ (dB)','Array fit SNR (dB)'],tab,[159,114,103,117])
    r.p('¹ SDR allows a 512-tap causal distortion filter. Each metric uses its own optimal output assignment. The release calc_sdr also appears in the evidence. It fits one gain without centering. A lower observation residual can result from a better mix fit even when individual speech sources remain distorted.')
    for v in arr:
        gain=mean(s['si_sdr'] for s in v['posterior']['scores'])-mean(s['si_sdr'] for s in v['iva']['scores'])
        r.p(f'{v["scene"]} • IVA to corrected posterior. Mean SI-SDR change {gain:+.2f} dB. Array fit SNR {v["initial_fit"]["array_reconstruction_snr"]:.2f} → {v["final_fit"]["array_reconstruction_snr"]:.2f} dB.')
    r.p('Released hop 128, minimum sigma 1e−4, churn 5 and reference weight 0.3 differ from paper settings 64, 1e−6, 30 and 1.3. The FCP fit, Gaussian IVA and second-order correction executed. A fixed trial prevents ground-truth SDR from deciding when to stop. Paper Table 1 row 2a reports 15.0 dB SI-SDR and 15.8 dB SDR. These three rooms use different signals, propagation and sample selection. Their means do not estimate the paper benchmark.')
    proof(r,['arraydps/scores_v3.json','arraydps/scene0/render.json','arraydps/scene0/release_pair.json'])
    page(r,'ArrayDPS | Full release program and affected meeting scores')
    old=prior_check['legacy']
    r.p(f'Loading the untouched upstream sampler through the old adapter reproduced all its local intermediates. Directly invoking the author separate.py with its own EMA loader exposed the error. Against the native program, the old graph matched {old["matching_scores"]}/11 sampled guidance tensors and differed by up to {old["reference_image_max_abs"]:.6f} in the final reference images. The input signal, latent sample and initial filter were identical.')
    r.p('An independent train/eval × parameter-graph test isolated the discrepancy. At step zero, keeping requires_grad enabled reproduced the release guidance in either model mode. Disabling it changed the score in either mode. Version 3 preserves the release graph and mode without updating weights. The corrected default matches all eleven hashes, both final reference-image arrays exactly, and both PCM16 virtual outputs within one quantization step. This measures one full deterministic scene on this hardware.')
    runs=[read(A/f'arraydps/scene{i}/release_adapter/run.json')['measurements'][0] for i in range(3)]
    r.p(f'400 steps per synthetic scene with the known source count. Sampling and final filter fit took {min(x["sampling_and_postfilter_seconds"] for x in runs):.1f}–{max(x["sampling_and_postfilter_seconds"] for x in runs):.1f} s, RTF {min(x["RTF"] for x in runs):.1f}–{max(x["RTF"] for x in runs):.1f}, peak allocated {max(x["peak_gpu_memory_bytes"] for x in runs)/1024**3:.2f} GiB. Other audit work shared the host.')
    table=[]
    for ds in ('libricss','notsofar'):
        archived=paired['legacy'][ds]['policies']; corrected=paired['corrected'][ds]['policies']
        for display, v in [('Raw',corrected['raw']),('Legacy K=2',archived['oracle']),('Release K=2',corrected['oracle']),('Release estimated K',corrected['estimated'])]:
            table.append([ds,display,f'{v["errors"]}/{v["length"]}',pc(v['cpWER']),f'{v["insertions"]}/{v["deletions"]}/{v["substitutions"]}'])
    r.table(['Dataset (18 clips each)','Condition','Errors / words','cpWER','I / D / S'],table,[110,142,90,65,86])
    r.p('The same 36 previously registered intervals, three physical channels, EMA checkpoint, seed, one 400-step draw and local Whisper large-v3-turbo were used. Raw transcripts matched across replays. cpWER assignment used references only in scoring. The K=2 runs were conditioned on source count. The estimated-count pipeline used the locked MDL fallback and retained the overlap-enriched selection. Meeting audio lacks synchronized clean targets, so cpWER here cannot apportion the errors between source fidelity and ASR response.')
    for ds in ('libricss','notsofar'):
        group=[v for v in paired['cases'] if v['dataset']==ds]
        delta=lambda v:v['corrected']['oracle']['errors']-v['legacy']['oracle']['errors']
        top=max(group,key=lambda v:abs(delta(v)))
        observed=read(A/f'arraydps/meetings/case_{top["case"]:02d}/score.json')
        h=max((v.split() for v in observed['scores']['oracle']['hyp'].values()),key=len)
        bigram=max(Counter(zip(h,h[1:])).values(),default=0)
        r.p(f'{ds}: {sum(delta(v)<0 for v in group)} clips had fewer word edits after the graph fix, {sum(delta(v)==0 for v in group)} tied and {sum(delta(v)>0 for v in group)} had more. The largest absolute change was {delta(top):+d} edits in case {top["case"]} ({top["session"]}). Insertions in that case changed from {top["legacy"]["oracle"]["insertions"]} to {top["corrected"]["oracle"]["insertions"]}. The longest revised output contained {len(h)} words and its most frequent consecutive word pair occurred {bigram} times.')
    proof(r,['arraydps/meetings/paired.json','arraydps/scene0/release_pair.json','arraydps/scene0/release_probe_native.json','arraydps/scene0/release_probe_frozen.json'])
    page(r,'Reproduction and paper-to-code index')
    r.p('From the own/baseline directory, use bash scripts/independent_audit.sh followed by spatial, mca, patse, beyond, phase, array, array-meetings, equations, rescore or tests. For a clean waveform replay set INDEPENDENT_AUDIT_DIR to a new writable directory. Keep the original assets on their registered paths. The report stage reads the archived delivery and validates all forty SpatialNet test batches.')
    r.p('Primary sources and their local PDF hashes are indexed in primary_sources.json. The mapping below lists definitions, starting lines, and which blocks actually ran. Training-only rows describe the saved recipe and evidence. The machine-readable CSV specifies the corresponding evidence folder and primary source per row.')
    with TABLE.open() as f:maps=list(csv.DictReader(f))
    for n in QUAL:
        r.h(n,2)
        link(r,'Primary paper',PAPERS[n][1])
        r.p('Checkpoint  '+WEIGHTS[n]+'  •  SHA-256  '+sha[n])
        rows2=[[x['paper_section'],x['file']+'  L'+x['line']+'  '+x['symbol'],x['executed_or_excluded']] for x in maps if x['model']==n]
        r.table(['Paper operation','Implementation','Execution status'],rows2,[130,218,145])
    r.finish()
    files=[p for p in A.rglob('*') if p.is_file() and p.name!='receipt.json' and '__pycache__' not in p.parts]
    env={}
    import sys
    for venv in ('.venv','.venv-gpu','.venv-phasecoder'):
        code='import importlib.metadata as m,json,sys; available={a.metadata["Name"].lower(): a.version for a in m.distributions() if a.metadata["Name"]}; print(json.dumps({"python":sys.version, "packages":{p:available.get(p) for p in ["torch","torchaudio","jax","flax","numpy","scipy","soundfile","meeteval","reportlab"]}}))'
        env[venv]=json.loads(subprocess.check_output([str(Path(venv)/'bin/python'),'-c',code],text=True))
    revision=subprocess.check_output(['git','log','-1','--format=%H','--','baselines/arraydps','baselines/beyond_der','baselines/phasecoder',
        'scripts/independent_audit*','experiments/independent_*.py','configs/independent_phase_bearings.json'],text=True).strip()
    receipt=dict(environments=env,audit_code_commit=revision,parent='ffc78373f1d2dd3eaa7591e09e547a3837b5437c',weights=sha,configs={n:digest(p) for n,p in CONFIGS.items()},
        source_hashes={str(p):digest(p) for p in [*Path('experiments').glob('independent_*.py'),*Path('scripts').glob('independent_audit*'),Path('baselines/arraydps/run.py'),Path('experiments/arraydps_guidance_replay.py'),Path('tests/test_arraydps_release_graph.py'),Path('tests/test_beyond_assignment_sequence.py'),Path('tests/test_phasecoder_frame_major.py'),Path('baselines/beyond_der/train.py'),Path('baselines/beyond_der/losses.py'),Path('baselines/phasecoder/extractor.py'),Path('baselines/phasecoder/frame_major.py'),Path('configs/independent_phase_bearings.json')]},
        evidence={str(p):digest(p) for p in sorted(files)},artifacts={str(p):digest(p) for p in (PDF,QT,TABLE,CHANGES,PDF.with_suffix('.md'),Path('docs/independent_reproducibility_audit.md'))},
        logs={str(p):digest(p) for p in sorted(Path('results/logs').glob('independent*.log'))},
        main_checkpoints_retrained=False,capacity_training='in-memory only on three supervised clips',system=platform.platform(),gpu=subprocess.check_output(['nvidia-smi','--query-gpu=name,driver_version,memory.total','--format=csv,noheader'],text=True).strip())
    (A/'receipt.json').write_text(json.dumps(receipt,indent=2))
def verify():
    from hashlib import sha256
    receipt=read(A/'receipt.json')
    for section in ('evidence','source_hashes','artifacts','logs'):
        for filename,expected in receipt[section].items():
            if digest(filename)!=expected:
                raise ValueError(f'{section}: changed {filename}')
    for name,expected in receipt['configs'].items():
        if digest(CONFIGS[name])!=expected:
            raise ValueError(f'Configuration changed: {name}')
    for name,expected in receipt['weights'].items():
        p=Path(WEIGHTS[name])
        if p.is_dir():
            h=sha256()
            for leaf in sorted(x for x in p.rglob('*') if x.is_file()):
                h.update(str(leaf.relative_to(p)).encode())
                h.update(leaf.read_bytes())
            actual=h.hexdigest()
        else:
            actual=digest(p)
        if actual!=expected:
            raise ValueError(f'Checkpoint changed: {name}')
    print(f"Verified {len(receipt['evidence'])} audit files, six checkpoints, six configurations, source hashes, logs and deliverables.")


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--verify',action='store_true')
    (verify if parser.parse_args().verify else main)()
