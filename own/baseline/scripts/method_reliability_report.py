"""Build the evidence-linked methods qualification from frozen measurements."""
import csv
import json
from pathlib import Path
import numpy as np
from reportlab.platypus import PageBreak

from evaluation.io import read_jsonl, digest
from scripts.reports import Report

M=Path('results/metrics/method_reliability')
B=M/'beyond'
A=M/'arraydps'
P=M/'phasecoder'
H=Path('results/metrics/four_model_validation')
T=Path('results/tables')


def read(path):
    return json.loads(Path(path).read_text())


def pct(x):
    return f'{100*x:.2f}%'


def csvfile(path,rows):
    with path.open('w',newline='') as f:
        out=csv.DictWriter(f,fieldnames=list(rows[0]));out.writeheader();out.writerows(rows)


def tables():
    q=list(csv.DictReader((T/'final_six_baseline_qualification.csv').open()))
    info=[
        ('VALID LOCAL REPRODUCTION','Main / LibriCSS ASR','PASS','PASS','PASS','PASS','PARTIAL'),
        ('VALID LOCAL REPRODUCTION','Main / NOTSOFAR tcpWER (local MC branch)','PARTIAL','PASS','PASS','PASS','PARTIAL'),
        ('VALID LOCAL REPRODUCTION','Conditional / target extraction with supplied DOA','PARTIAL','PASS','PASS','PASS','PARTIAL'),
        ('LIMITED REPRODUCTION','Diagnostic / counting and identity failure','PARTIAL','PARTIAL','PASS','PARTIAL','BLOCKED'),
        ('VALID LOCAL REPRODUCTION','Component / official embedding and specified localization decoder','PASS','PASS','PASS','PARTIAL','PARTIAL'),
        ('VALID LOCAL REPRODUCTION','Conditional / 400-step excerpt separation, count policy specified','PARTIAL','PASS','PASS','PASS','PARTIAL')]
    detail=[
        (q[0]['evidence'],q[0]['result']),
        (q[1]['evidence'],q[1]['result']),
        (str(H/'patse/test.json'),q[2]['result']),
        (str(B/'eval_physical/summary.json'),f"Historical decoupled 67.83% DER. Matched short fine-tune, simultaneous batch, {pct(read(B/'eval_physical/summary.json')['results']['notsofar_test/running/native']['DER'])} at native thresholds. Both local."),
        (str(P/'summary.json'),'Single-active LOCATA 0/270 raw Colab and 235/270 common-gain signed. Physical controlled 93/96 under signed mapping.'),
        (str(A/'summary.json'),'13 known targets, 5 crops/3 simulated scenes. Full-image SI-SDR gains +0.35/-0.36 dB at 4/7 microphones. Worsened real cpWER on both 18-crop cohorts.')]
    out=[]
    for old,ratings,(path,result) in zip(q,info,detail,strict=True):
        grade,role,arch,ck,end,perf,paper=ratings
        out.append(dict(model=old['model'],verdict=grade,use=role,architecture_fidelity=arch,
            checkpoint_validity=ck,end_to_end=end,performance_validity=perf,paper_reproduction_fidelity=paper,
            measurement=result,checkpoint=old['checkpoint'],checkpoint_sha256=old['checkpoint_sha256'],
            configuration=old['config_or_frozen_run'],prior_entrypoint=old['reproduce'],
            evidence=path,paper_difference=old['paper_difference'],equation_map=old['equation_map'],
            additional_checkpoints=(str(B/'real_serial/averaged.pt')+' | '+str(B/'real_physical/averaged.pt')
                +' | checkpoints/beyond_der_local_baseline/averaged.pt | checkpoints/beyond_der_local_eda_baseline/averaged.pt') if 'Beyond' in old['model'] else '',
            diagnostic_command={'Beyond':'training, scoring','PhaseCoder':'phase','ArrayDPS':'array, array-level'}.get(old['model'].split()[0],'See prior entrypoint')))
    csvfile(T/'method_reliability_qualification.csv',out)
    mapping=[
     ('SpatialNet','Narrow/cross-band residual blocks and complex reconstruction','docs/specs/spatialnet.md','baselines/spatialnet/system.py',out[0]['evidence'],'Official Small, local supervised weights. Energy selection at supplied boundaries.'),
     ('MCA-DCF-DS','NSD activity; Eq.6 multichannel input; speaker masks, SCM and MVDR','docs/specs/mca_dcf_ds.md','baselines/mca_dcf_ds/components.py',out[1]['evidence'],'Frozen local MC branch, reference-channel NSD, shared estimated RTTM.'),
     ('PATSE','Eqs.1–14 MCFF, measured/predicted IPD, target-conditioned FiLM, activity-aware loss','docs/specs/patse.md','baselines/patse/components.py',out[2]['evidence'],'TIGER and paper-based reconstruction. Local dimensions and room supervision.'),
     ('Beyond DER','Eqs.1–2 convolution-bypassed summary, TA/EDA attractors, U times normalized A','baselines/beyond_der/model.py','experiments/method_audit_beyond.py',str(B/'protocol.json'),'Whole recording, native 10 ms outputs. EDA uses shuffled frames and LSTM.'),
     ('Beyond DER','Sec.III-A ordered slots and threshold first stop, including all-positive fallback N','baselines/beyond_der/losses.py','experiments/method_score_beyond.py',str(B/'eval_original_dev/summary.json'),'No existence sorting. Per-session optimal identity assignment only in scoring.'),
     ('Beyond DER','Eqs.3–4 per-record BCE Hungarian PIT, existence BCE','baselines/beyond_der/losses.py','experiments/method_audit_beyond.py',str(B/'ta.json'),'Matched first S candidates per cited predecessor; exhaustive permutations on 1/2/4.'),
     ('Beyond DER','Eqs.5–9 p=sigmoid(z)^alpha sigmoid(L)^beta, per-speaker mean of positive/negative frame means, empty and hybrid terms','baselines/beyond_der/losses.py','experiments/method_train_beyond.py',str(B/'real_protocol.json'),'Speaker-hybrid alpha 2 from local alpha 1. Existence 0.1, gated 0.5, empty 0.1; beta 1.'),
     ('Beyond DER','Sec.IV batch 8, estimated-count top-ten Dev checkpoint average','baselines/beyond_der/physical_batch.py','tests/test_beyond_physical_batch.py',str(B/'real_physical/history.json'),'Real-frame joint BN; equal-length native output, parameter gradients and buffers tested. Twelve-epoch diagnostic.'),
     ('PhaseCoder','STFT, geometry encoder, transformer CLS and three softmax heads','baselines/phasecoder/extractor.py','vendor/phasecoder/phasecoder_jax/phasecoder_model.py',str(H/'phasecoder/summary.json'),'Official JAX forward, 95 restored leaves; limits of released microphone positional ordering retained.'),
     ('PhaseCoder','Paper Eqs.6–10 centroid-relative Cartesian direction/range, evaluation of physical bins','evaluation/locata.py','experiments/method_audit_phase.py',str(P/'summary.json'),'Known bearings, channel-order and rotation controls; elevation bounds unavailable.'),
     ('ArrayDPS','EDM denoiser, conditional score, Heun steps, blind filter and IVA warm start','vendor/arraydps/src/sampler_spatial_v1_reverb_iva_8kHz.py','baselines/arraydps/run.py',str(H/'arraydps/protocol.json'),'Official executable settings, one seeded trial; paper Appendix differences retained.'),
     ('ArrayDPS','FCP inverse-power weighted fit and all-mic waveform reconstruction guidance','vendor/arraydps/src/FCP.py','experiments/method_audit_array.py',str(A/'data_terms.jsonl'),'Same unpadded final FCP operator applied to initial IVA and saved final virtual estimates.'),
     ('ArrayDPS','Reverberant clean image = early + tail; optimal source permutation and source SDR','vendor/arraydps/separate.py','vendor/arraydps/sdr.py',str(A/'source_images.jsonl'),'Separate source-image and mixture-consistency scores, independent of ASR.')]
    headers=['model','paper_operation','paper_or_upstream_code','local_or_scoring_code','evidence','scope']
    rows=[dict(zip(headers,x,strict=True)) for x in mapping]
    for row in rows:
        for key in headers[2:5]:
            assert Path(row[key]).is_file(),row[key]
    csvfile(T/'method_reliability_equation_code.csv',rows)
    return out


def beyond(r):
    r.h('Speaker counting and whole-meeting identity')
    old=read(H/'beyond/decoupled/summary.json')['decoupled_historical']
    r.p(f"The cited {pct(old['DER'])} belongs to the decoupled TA control. It uses a Dev-selected activity threshold of 0.25 and a first-stop threshold of 0.5. All 129 NOTSOFAR test meetings emitted count six. Their reference counts ranged from three to seven. Miss, false alarm and confusion contributed {pct(old['MI'])}, {pct(old['FA'])} and {pct(old['CF'])}. The local speaker-hybrid alpha-two model is a separate checkpoint. Its historical native-threshold DER was 70.44%.")
    r.p(f"One native forward and one whole-session optimal ID assignment were used per recording. The largest clock residual was {old['max_clock_residual_s']*1000:.3f} ms. Allowing a new ground-truth permutation every five seconds on exactly the same binary predictions reduced confusion to {pct(old['confusion_5s_oracle_fraction'])}. This measures a long-range identity deficit. Crossings, merges and intermittent slots can all contribute; these scores cannot identify every crossing.")
    r.p("The preserved 24 hash-selected, 12-second timelines illustrate two failure modes. In MTG_32105 a detected uninterrupted talker occupies the wrong session-matched lane at 0.25. In MTG_32086 an overlap near 56 s is mostly absorbed into one track. Native 0.5 leaves long stretches empty. The six original panels remain in results/figures/beyond_activity_review.")
    dev=read(B/'eval_original_dev/summary.json')['results']
    r.table(['Decoupled control, 36 Dev meetings','Estimated count DER','GT-count DER'],[[k,pct(dev['notsofar_dev/'+key+'/native']['DER']),pct(dev['notsofar_dev/'+key+'/oracle']['DER'])] for k,key in [('Stored BN statistics','running'),('Per-record statistics, diagnostic','per_record')]], [245,124,124])
    r.p("On all 36 Dev sessions the raw existence probabilities had a local increase somewhere in the nine slots. None had a valid later slot above 0.5 after the first stop. Substituting the reference count while keeping the posteriors fixed barely changed DER. The session ID result and the Dev substitution constrain the contribution of count clipping.")
    r.h('Synthetic supervision and the corrective training trial',2)
    rows=[]
    for name in ('ta','eda'):
        for mode in ('serial','physical'):
            d=read(B/f'{name}_{mode}_bn.json')
            rows.append([name.upper()+' / '+mode,str(d['steps']),', '.join(str(x['count']) for x in d['history'][-1]['fixed']),
                ' / '.join(pct(x['DER']) for x in d['history'][-1]['fixed']),str(d['passed'])])
    r.table(['Model / BN','Updates','Counts 1/2/4','DER, each clip','Passed'],rows,[115,60,78,175,65])
    r.p("The same 32-second 1/2/4-speaker excerpts were rendered from known segment times. The test required two consecutive evaluations with correct first-stop count and DER at most 5% on each clip. PIT was checked against all label permutations. Holding the serial TA weights fixed and using live per-record statistics gave zero frame DER on its three training clips. This is an overfit diagnostic. Model capacity and running statistics both affect its result. The two stochastic serial replays had different final values.")
    r.flow.append(PageBreak())
    r.h('Transfer after changing training-batch normalization')
    protocol=read(B/'real_protocol.json')
    r.p(f"Both arms started from the same trained local alpha-one average. Training had {len(protocol['train'])} sessions and Dev had {len(protocol['dev'])}. Stored feature and label hashes matched the original feature cache. Adam at 1e-5, eight examples, first-S PIT, alpha-two speaker-hybrid loss, clip norm five, 600-second cap and 10-second chunk shuffle were shared. Twelve epochs gave 192 updates per arm. Each arm averaged the ten checkpoints with lowest pooled Dev DER. Activity and existence thresholds were fixed at 0.5.")
    r.p("The corrected implementation normalizes across true frames of the whole batch once per layer, with no padding or attention across sessions. The control accumulates gradients with one BN update per recording. A native equal-duration batch matched outputs, gradients and BN buffers; unequal-duration inference matched separate original forwards.")
    lines=[]
    for mode in ['serial','physical']:
        for key,metrics in read(B/f'eval_{mode}/summary.json')['results'].items():
            lines.append([mode+' / '+key.split('/')[0],str(metrics['recordings']),*[pct(metrics[k]) for k in ['DER','MI','FA','CF','JER']],f"{metrics['first_stop_count_mae']:.2f}"])
    r.table(['Batch / corpus','N','DER','MI','FA','CF','JER','Count MAE'],lines,[119,26,50,49,49,49,55,56])
    for mode in ['serial','physical']:
        data=read(B/f'eval_{mode}/summary.json')['results']['notsofar_test/running/native']
        hist=', '.join(f'{k}: {v}' for k,v in sorted(data['count_hist'].items()))
        curve=read(B/f'real_{mode}/history.json')
        r.p(f"{mode.capitalize()} first-stop distribution on NOTSOFAR (count: meetings) is {hist}. Training plus serial Dev validation took {sum(x['seconds'] for x in curve)/60:.2f} minutes; peak allocated GPU memory was {max(x['gpu_peak_bytes'] for x in curve)/2**30:.2f} GiB.")
    r.p("On NOTSOFAR the simultaneous arm had more false-alarm time, lower confusion, and better JER despite worse DER. The paired meeting-bootstrap increase in DER was 15.90 percentage points (95% interval 13.48 to 18.44). The held-out meetings and LOCATA eval recordings are disjoint from these train/dev groups and were previously inspected in the project. These are diagnostic transfers, with no newly blinded test claim. Restoring true batches fixes a demonstrated optimization discrepancy; the real-data results still show a counting and identity failure. Local initialization lacks the 800,000-mixture, approximately 80,000-hour pretraining and matched fine-tuning corpus. Their individual causal effects remain unresolved. The frozen historical and both diagnostic checkpoints are retained.")


def phase(r):
    r.h('Physical localization with the released PhaseCoder')
    s=read(P/'summary.json')
    r.p("The strict JAX loader restores 95 leaves. Official and local outputs agreed for all 664 archived real frames, including all three heads and the 256-dimensional embedding. Localization uses 250 ms at 16 kHz, the first eight measured microphones of the 12-mic LOCATA benchmark2 recordings and a common 48-to-16 kHz resampler. Each of 26 static eval recordings contributes every eligible frame. The ground truth is its source-specific array VAD (at least 50% active) and tracked source position relative to the selected microphone centroid. Global +x, then counterclockwise toward +y, defines the azimuth. Circular residuals wrap at 180 degrees.")
    g=s['original']['geometry_clock']
    r.p(f"A label-independent propagation cross-check used 28 physical microphone pairs on each of {g['windows']} single-source task1 windows at 48 kHz. The average absolute GCC-PHAT discrepancy from measured geometry was {g['true_delay_mae_samples']:.2f} samples. Inverting the time difference gave {g['inverted_mae_samples']:.2f} and reversing the geometry order gave {g['reversed_channel_mae_samples']:.2f}. This supports native clock sign and channel ordering.")
    group=s['original']['groups']
    r.table(['Input level','Azimuth decoder','Hits / 270','Finite / 270','Finite MAE'],[
        [lev,dec,f"{v['correct']} / 270",f"{v['covered']} / 270",f"{v['conditional_MAE']:.2f} deg"] for lev in ('raw','common') for dec in ('colab','signed')
        for v in [group[lev+'/'+dec+'/single']]], [85,135,90,90,93])
    r.p("The Colab display assigns k*360/37 degrees to finite bin k. The previously examined signed grid assigns -180+10k; bin 37 is an abstention. A single gain set peak to 0.9 across the aligned recording; observed factors were %.2f to %.2f. With unchanged argmax logits, these decoder choices can place a prediction near the opposite bearing. The raw signed accuracy is also limited by 238 abstentions. The gain and signed convention are explicit local transfer conditions."%tuple(s['original']['common_gain_range']))
    known=s['synthetic_direct_path']['summaries']
    r.table(['2 m direct-path control','Unsigned hits / 96','Signed hits / 96'],[[name,str(known[k+'/colab']['correct']),str(known[k+'/signed']['correct'])] for name,k in
        [('Native order, 12 bearings','native'),('Reverse samples and mic positions together','joint_permutation'),('Rotate geometry and expected bearings +90 degrees','rotate_coordinates')]], [260,116,117])
    r.p("Eight speech snippets from one recorded dry source were reused at twelve known spaced bearings on measured 3-D geometry, with spherical delays and distance decay. These 96 cells share the same source and snippets. The joint permutation and 90-degree rotation test the physical coordinate response. They do not establish invariance for every array. In the released model, frame-major acoustic patch ordering and the per-microphone repeat for positional embeddings differ. These controls do not isolate the causal effect of that implementation detail.")
    multi=group['common/signed/multiple']
    r.p(f"On multiple-active frames the single azimuth head was within 10 degrees of its nearest active reference on {multi['correct']}/{multi['frames']} frames, covering {multi['correct']}/{multi['sources']} active source instances ({pct(multi['source_recall'])}). This matching is diagnostic. A single output cannot localize every simultaneous source.")
    v=group['common/signed/single'];u=group['raw/signed/single']
    r.p(f"Distance uses the finite Colab mapping 0.1 + k*5.9/12 m. Single-source conditional distance MAE was {u['distance_conditional_MAE_m']:.2f} m on {u['distance_covered']} raw frames and {v['distance_conditional_MAE_m']:.2f} m on {v['distance_covered']} common-gain frames. The known 2 m direct-path control gave {known['native/signed']['distance_conditional_MAE_m']:.2f} m on {known['native/signed']['distance_covered']}/96 finite distance outputs. The elevation head's bins and no-source output are retained; the mapping from the trained elevation classes to physical angles remains undocumented. NOTSOFAR speaker-ID transfer uses different labels.")
    r.p("A second, existing RSL-1K result on 80 recordings and 12,220 active frames gave 0.33% Acc@10 with the Colab decoder and 77.42% with the signed decoder at the same common gain. These data and LOCATA were previously examined. At fixed common gain, switching decoder increased single-source Acc@10 by 87.04 percentage points (26-recording paired bootstrap 95% interval 81.86 to 91.58). The weights respond to real bearings; native 0/270 cannot isolate model or corpus mismatch. Distance, elevation, abstentions and multi-source coverage still constrain claims.")


def array(r):
    r.h('ArrayDPS source fidelity and speech recognition')
    s=read(A/'summary.json');fit=read_jsonl(A/'data_terms.jsonl')
    r.p("The public anechoic EMA prior, 8 kHz shared resampling, power-of-two padding, 100-iteration IVA initialization, 400 EDM steps with Heun correction and blind FCP filter fitting were retained. Reference images were fitted after trimming padding. The distributed executable uses minimum sigma 1e-4, churn 5, hop 128 and reference weight 0.3; the reported paper settings are 1e-6, 30, 64 and 1.3. Executable guidance uses a jointly normalized gradient, an early reference term with step/SNR gates and a filter switch at step 100. One fixed trial avoids the upstream clean-reference stopping rule.")
    r.p(f"Five aligned three-second crops from three released NOTSOFAR simulated validation scenes contain 13 target instances. The full reference image is direct/early plus late reverberation at mic 0, as in the original evaluator. Source metrics use the common annotated interior (32-sample edge guard at 8 kHz); sensor residuals use the full unpadded three seconds. Adding all released full images and noise reconstructs the mixture at a minimum {min(x['input_decomposition_snr_db'] for x in fit):.2f} dB. Each source score uses a one-to-one optimal SI-SDR permutation on the same scored clock. The table gives target-macro dB. This set uses known speaker count.")
    lines=[]
    for c in [4,7]:
        for k,name in [('mixture','Raw'),('iva_fcp','IVA + refit'),('posterior400','Posterior 400')]:
            v=s['source_images'][f'{c}/early_plus_late/{k}']
            lines.append([str(c),name,*[f'{v[key]:.2f}' for key in ('si_sdr','official_sdr','waveform_sdr','target_interference_db','projected_residual_db')]])
    r.table(['Mics','Estimates','SI-SDR','Released SDR','Waveform SDR','Target / interf.','Proj. / residual'],lines,[40,104,53,73,79,72,72])
    r.p("For the decomposition, each centered estimate was projected onto its target and onto the span of the known concurrent reference images. The additional projection energy represents correlated interference. The orthogonal residual can contain noise, time filtering, speech distortion and mismatch. These ratios give a diagnostic decomposition with instantaneous gains; they do not label individual acoustic artifacts.")
    means=lambda c,k:np.mean([x[k]['array_reconstruction_snr'] for x in fit if x['channels']==c])
    r.p(f"The upstream data term is mean over microphones of the time-summed squared reconstruction residual. With the same final FCP operator it fell in all ten paired warm-start/final comparisons. Mean all-mic reconstruction SNR rose from {means(4,'IVA'):.2f} to {means(4,'posterior400'):.2f} dB at four mics and from {means(7,'IVA'):.2f} to {means(7,'posterior400'):.2f} at seven. CPU replay of the final image agrees with the stored CUDA image to at least {min(x['cpu_vs_saved_image_snr_db'] for x in fit):.1f} dB. A lower sensor residual can coexist with a worse target image. The full posterior density and monotonic per-step convergence were not measured.")
    lines=[]
    for ds,methods in s['meetings'].items():
        for name,v in methods.items():
            lines.append([ds,'Raw mic 0' if name=='raw' else 'Separated',str(v['length']),str(v['insertions']),str(v['deletions']),str(v['substitutions']),pct(v['errors']/v['length'])])
    r.table(['Corpus','Signals','Words','I','D','S','cpWER'],lines,[93,113,52,49,49,53,84])
    r.p("The 18 LibriCSS crops came from nine parent sessions; the 18 NOTSOFAR crops came from 18 meetings. All cropped scenes had two known sources and the acoustic MDL counter also returned two in every case. The sampler received three microphones and emitted two reference images. CPU-int8 Whisper large-v3-turbo and MeetEval were identical in both conditions. On LibriCSS deletions fell while substitutions rose sharply. On NOTSOFAR both substitutions and deletions increased. Across the 36 excerpts there were no clipped reference-image samples at absolute amplitude 1, no empty separated hypothesis streams and two identical nonempty stream transcripts. These checks exclude a wholesale identical-stream or scoring-permutation explanation. The estimated cpWER increase was 24.69 percentage points on LibriCSS (nine-parent bootstrap 95% interval 7.73 to 41.41) and 30.12 on NOTSOFAR (18-meeting interval 15.85 to 45.63). Real source-image SDR is unavailable.")
    r.flow.append(PageBreak())
    r.h('Input-level and ASR-level controls')
    rows={}
    ids=[0,8,17,18,26,35]
    for i in ids:
        folder=A/'level'/f'case_{i:02d}'
        orig=read(folder/'asr_level_original.json')
        high=read(folder/'asr_level_common.json')
        pair=read(folder/'paired.json')
        assert orig['case']==high['case']==pair['case']==i
        v=rows.setdefault(pair['dataset'],[])
        v.append([pair['raw'],orig['results']['raw']['score'],pair['official'],orig['results']['separated']['score'],
                  pair['common_gain'],high['results']['separated']['score']])
    presented=[]
    level_rows=[]
    for ds,vec in rows.items():
        conditions=['Raw, native','Raw, increased at ASR','Sampler native, ASR native','Sampler native, ASR increased',
            'Sampler increased, inverse gain at ASR','Sampler increased, ASR increased']
        for j,name in enumerate(conditions):
            e=sum(a[j]['errors'] for a in vec);n=sum(a[j]['length'] for a in vec)
            presented.append([ds,name,f'{e}/{n}',pct(e/n)])
            level_rows.append(dict(dataset=ds,condition=name,crops=len(vec),words=n,errors=e,cpWER=e/n))
    csvfile(T/'method_reliability_array_gain.csv',level_rows)
    r.table(['Dataset','Processing condition','Errors / words','cpWER'],presented,[86,224,103,80])
    r.p("The upstream speech prior trains on scaled single sources, and warm initialization rescales each IVA source to standard deviation 0.057. The official meeting input path retains the decoded level. Median raw three-microphone RMS was -50.84 dBFS for LibriCSS and -55.43 dBFS for NOTSOFAR. The first, middle and last excerpt of each original 18-crop roster were selected by index. A single positive gain sets the input RMS across all three microphones to 0.057, using the published prior scale as a diagnostic level. Inverse scaling before ASR isolates the change within the sampler. Scaling the archived outputs before ASR changes recognition alone. Only these six excerpts were reprocessed with gain, the same seed, 400 steps, source count, model and scorer. The main 36-crop evaluation retains its original physical input levels and outputs. These six cases are a sensitivity check on an exposed cohort.")
    counts={ds:[row for row in level_rows if row['dataset']==ds] for ds in rows}
    for ds,series in counts.items():
        orig,post,pre,both=[row['errors'] for row in series[2:]]
        r.p(f"On {ds}, changing just the input to the sampler replaces {orig} word errors with {pre}. Changing only the ASR input level gives {post}. Applying both changes gives {both}. The reference denominator is {series[0]['words']} for every condition. Stage-specific sensitivity and the lack of real isolated speech references limit causal attribution of individual ASR errors.")
    r.p("NOTSOFAR case 26 alone produced 108 insertions under sampler gain with inverse scaling before ASR. Its second hypothesis contained 112 words with a long numeric sequence. Lacking an isolated reference for that stream, the data do not resolve whether the acoustic model, the recognizer, or their interaction produced the sequence. Independent scoring of the five author-curated released demos previously gave -0.04 dB raw and 16.31 dB for author-selected images. The authors produced those multichannel separation outputs; only their saved images can be rescored from the demonstration inputs. The difference in corpus and trial selection limits comparison with the local cohort.")


def main():
    q=tables()
    r=Report('six_method_reliability','Reliability of six multi-speaker baselines',stable_output=True)
    r.p('Final methods qualification • 23 November 2026 • local Ubuntu / RTX 5080. Each verdict applies to the task and input contract shown. Held-out transfers, author-implementation agreement and original-paper numerical replication carry separate evidence.')
    r.table(['Model','Qualification','Use in a paper'],[[p['model'].split(',')[0],p['verdict'].replace('_',' '),p['use']] for p in q],[94,148,251])
    r.table(['Model','Arch.','Weights','E2E','Perf.','Paper'],[[p['model'].split(',')[0]]+[p[key] for key in ('architecture_fidelity','checkpoint_validity','end_to_end','performance_validity','paper_reproduction_fidelity')] for p in q],[125,70,70,64,72,92])
    r.p("PASS indicates quantitative or implementation evidence for the declared scope. PARTIAL identifies an unresolved component or narrower support. BLOCKED in the paper column identifies missing necessary pretraining assets. No model established equivalence to the entire publication. For the frozen main comparisons, SpatialNet-Small achieved 22.38% against 26.45% raw WER over 4,479 utterances of nine held-out LibriCSS parents; the ground-truth stream oracle was 20.50%. The local MCA MC branch achieved 29.21% against 37.79% raw pooled tcpWER on four additional locked NOTSOFAR meetings and 5,194 words.")
    r.p("PATSE with supplied target direction improved mean SI-SDR by 5.75 dB for two speakers and 6.88 dB for three across 30 held-out target requests. It lost 1.34 dB on the six single-speaker controls. Recorded LOCATA eSTOI rose from 0.183 to 0.245 with the stored alignment. Conditions, local training and unpublished architectural choices remain part of its comparison label.")
    r.flow.append(PageBreak());beyond(r);r.flow.append(PageBreak());phase(r);r.flow.append(PageBreak());array(r)
    r.flow.append(PageBreak())
    r.h('Evidence and replay')
    r.table(['Qualified checkpoint','SHA-256 prefix','Selection'],[
        [p['model'].split(',')[0],p['checkpoint_sha256'][:16],tag] for p,tag in zip(q,[
            'Local epoch one, 10,000 supervised updates','Locked local MC separator',
            'Local 77-room target extractor','Historical local speaker-hybrid alpha two',
            'Official v1 checkpoint tree','Official anechoic diffusion EMA'],strict=True)],[135,115,243])
    extra=[('Historical decoupled TA',Path('checkpoints/beyond_der_local_baseline/averaged.pt')),
           ('Local EDA',Path('checkpoints/beyond_der_local_eda_baseline/averaged.pt')),
           ('Matched serial TA',B/'real_serial/averaged.pt'),('Matched simultaneous TA',B/'real_physical/averaged.pt')]
    r.table(['Additional Beyond DER weights','SHA-256 prefix'],[[name,digest(path)[:16]] for name,path in extra],[245,248])
    r.table(['Replay stage','Command at project root'],[[label,'bash scripts/method_reliability.sh '+stage] for label,stage in [
        ('TA and EDA on known targets','capacity'),('Matched batch-normalization training','training'),
        ('Full-recording TA diagnostics','scoring'),('Physical direction and clock checks','phase'),
        ('Array image and sensor residuals','array'),('Paired sampler / recognizer gain replay','array-level'),
        ('Regenerate the PDF, tables and intervals','report'),('Read-only artifact verification','verify')]], [222,271])
    r.p("The model-level CSV carries exact immutable checkpoint paths, SHA-256, configs, legacy commands, extra diagnostic weights and scoring scope. The equation-code CSV lists the executed operations and raw measurement paths. The new batch training, inference, localization and separation controls have independent entry points in scripts/method_reliability.sh. The original data, prior reports and qualified weights are verified by the original delivery manifests. The updated sources and measured outputs are indexed in results/logs/method_reliability_delivery.json.")
    r.p("Primary sources: Samarakoon and Zhu, Beyond DER, arXiv 2609.27315, III–IV. Dementyev et al., PhaseCoder, ICML 2026, and google-deepmind/phasecoder. Xu et al., ArrayDPS, ICML 2025 and the official ArrayDPS distribution, commit 750ac2b7c75458f4ca5bad203dafda528f575e55. Original benchmark tables and local transfers have different data and supervision.")
    r.finish()

if __name__=='__main__':
    main()
