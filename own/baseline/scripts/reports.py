"""Rebuild evidence-linked PDF and Markdown reports from measured result files."""
from pathlib import Path
import json,re,html,os
import pandas as pd
import pymupdf
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle,Flowable,PageBreak,KeepTogether
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet,ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.enums import TA_LEFT
from scripts.report_full_cohort import full_cohort_evidence
from scripts.report_locata_transfer import transfer_evidence
from scripts.report_nsd_full import nsd_evidence
from scripts.report_synthesis import synthesis_evidence
from scripts.report_completion_followup import completion_followup
from scripts.report_supervised_extension import supervised_extension
from scripts.report_original_asr_followup import original_asr_followup
from scripts.report_raise_workflow import raise_workflow_followup
from scripts.report_non_api_followup import non_api_followup
from scripts.report_existence_calibration import existence_calibration_followup
from scripts.report_measured_recovery import measured_recovery
ROOT=Path(__file__).resolve().parents[1]
FONT='/usr/share/fonts/truetype/dejavu/'
pdfmetrics.registerFont(TTFont('DejaVu',FONT+'DejaVuSans.ttf'));pdfmetrics.registerFont(TTFont('DejaVu-Bold',FONT+'DejaVuSans-Bold.ttf'))
pdfmetrics.registerFontFamily('DejaVu',normal='DejaVu',bold='DejaVu-Bold',italic='DejaVu',boldItalic='DejaVu-Bold')
styles=getSampleStyleSheet()
for name in ['Normal','Title','Heading1','Heading2','Heading3']:
 styles[name].fontName='DejaVu';styles[name].textColor=colors.HexColor('#172B3A')
for name in ['Title','Heading1','Heading2','Heading3']:
 styles[name].keepWithNext=True
styles['Normal'].fontSize=9;styles['Normal'].leading=12;styles['Normal'].spaceAfter=5
styles['Title'].fontSize=23;styles['Title'].leading=28;styles['Title'].spaceAfter=20
styles['Heading1'].fontSize=14;styles['Heading1'].leading=18;styles['Heading1'].spaceBefore=13
styles['Heading2'].fontSize=11;styles['Heading2'].leading=15;styles['Heading2'].spaceBefore=10
styles.add(ParagraphStyle('Cell',fontName='DejaVu',fontSize=7,leading=10,textColor=colors.HexColor('#172B3A')))
styles.add(ParagraphStyle('CaptionSmall',fontName='DejaVu',fontSize=7.5,leading=10,textColor=colors.HexColor('#455A64'),spaceAfter=12))
def markup(s):
 s=html.escape(str(s));s=re.sub(r'\*\*(.*?)\*\*',r'<b>\1</b>',s);return s

class VectorFigure(Flowable):
 def __init__(self,path,placements):
  super().__init__()
  self.path=path
  self.placements=placements
  self.hAlign='CENTER'
  with pymupdf.open(path) as src:
   w,h=src[0].rect.width,src[0].rect.height
  factor=min(493/w,280/h)
  self.width,self.height=w*factor,h*factor
 def draw(self):
  x,y=self.canv.absolutePosition(0,0)
  self.placements.append((self.canv.getPageNumber()-1,self.path,x,y,self.width,self.height))

class Report:
 def __init__(self,name,title,stable_output=False):self.name=name;self.stable_output=stable_output;self.flow=[];self.md=[];self.placements=[];self.title=title;self.h(title,0)
 def h(self,text,level=1):self.md.append('#'*(level+1)+' '+text+'\n');self.flow.append(Paragraph(markup(text),styles['Title' if level==0 else 'Heading'+str(min(level,3))]))
 def p(self,text):self.md.append(text+'\n');self.flow.append(Paragraph(markup(text),styles['Normal']))
 def table(self,headers,rows,widths=None):
  self.md+=['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']
  self.md+=['| '+' | '.join(str(v) for v in row)+' |' for row in rows];self.md.append('')
  data=[[Paragraph(markup(x),styles['Cell']) for x in row] for row in [headers]+rows]
  table=Table(data,colWidths=widths or [493/len(headers)]*len(headers),repeatRows=1,hAlign='LEFT')
  table.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#E8F0F5')),('LINEBELOW',(0,0),(-1,0),.6,colors.HexColor('#607D8B')),('VALIGN',(0,0),(-1,-1),'TOP'),('BOTTOMPADDING',(0,0),(-1,-1),6),('TOPPADDING',(0,0),(-1,-1),6),('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,colors.HexColor('#F7F9FA')]),('LINEBELOW',(0,-1),(-1,-1),.5,colors.HexColor('#90A4AE'))]));self.flow.extend([KeepTogether([table]) if len(rows)<=6 else table,Spacer(1,10)])
 def fig(self,name):
  p=ROOT/'results/figures'/f'{name}.pdf';caption=p.with_suffix('.caption.txt').read_text().strip()
  img=VectorFigure(p,self.placements)
  group=[img,Paragraph(markup(caption),styles['CaptionSmall'])]
  # Keep a section heading with its first figure instead of stranding it on
  # the preceding page. Paragraph keepWithNext does not span nested groups.
  if self.flow and isinstance(self.flow[-1],Paragraph) and self.flow[-1].style.name.startswith('Heading'):
   group.insert(0,self.flow.pop())
  self.flow.append(KeepTogether(group));self.md+= [f'![{name}](../figures/{name}.png)\n',caption+'\n']
 def finish(self):
  out=ROOT/'results/observations';out.mkdir(exist_ok=True)
  text_tmp=out/(self.name+'.md.tmp')
  pdf_tmp=out/(self.name+'.pdf.tmp')
  text_tmp.write_text('\n'.join(self.md))
  def footer(canvas,doc):
   canvas.setFont('DejaVu',7);canvas.setFillColor(colors.HexColor('#607D8B'));canvas.drawString(51,27,'Multi-speaker baseline audit · measured diagnostics and limits');canvas.drawRightString(544,27,str(doc.page))
  doc=SimpleDocTemplate(str(pdf_tmp),pagesize=(595,842),rightMargin=51,leftMargin=51,topMargin=45,bottomMargin=45,title=self.title,author='Baseline research workspace',invariant=True if self.stable_output else None)
  doc.build(self.flow,onFirstPage=footer,onLaterPages=footer)
  merged=pdf_tmp.with_suffix('.vector.tmp')
  from contextlib import ExitStack
  with pymupdf.open(pdf_tmp) as output,ExitStack() as sources:
   handles={}
   for page,path,x,y,w,h in self.placements:
    if path not in handles:handles[path]=sources.enter_context(pymupdf.open(path))
    sheet=output[page]
    top=sheet.rect.height-y-h
    sheet.show_pdf_page(pymupdf.Rect(x,top,x+w,top+h),handles[path],0)
   output.save(merged,garbage=3,deflate=True,no_new_id=self.stable_output)
  merged.replace(pdf_tmp)
  for path in (pdf_tmp,text_tmp):
   with path.open('rb') as stream:os.fsync(stream.fileno())
   path.replace(path.with_suffix(''))
def pct(v):return f'{100*v:.2f}%'
def sc_miss_attribution_evidence(r):
 s=json.loads((ROOT/'results/metrics/sc_miss_mechanisms/summary.json').read_text())
 r.flow.append(PageBreak());r.h('SC failure attribution: speaker absence despite retained activity')
 r.p('Research question: are the nine completely missed speakers absent because VAD detected none of their speech? Setup: audit the saved pre-clustering VAD and final activity intervals from the original cited initializer, with unchanged predictions and the existing session assignment. All 480 dev/test speaker instances are audited; the following attribution conditions on the nine exact-zero test misses. GT defines solo intervals only, so overlapping speakers cannot supply the measured VAD coverage.')
 r.p(f"Evidence: all {s['test_exact_zero_speaker_misses']} missed speakers have some VAD-covered solo speech. Of {s['missed_speaker_solo_seconds']:.3f} solo speaker-seconds, {s['missed_speaker_solo_vad_seconds']:.3f} ({pct(s['missed_speaker_solo_vad_recall'])}) remain in VAD and the final activity output under other session-mapped IDs. The cohort spans {s['independent_missed_parent_sessions']} parent sessions; no population CI is claimed for this selected nine-instance subset.")
 r.fig('sc_missed_speaker_vad_attribution')
 r.p('Interpretation: complete VAD non-detection cannot by itself explain these speaker-level misses. All nine cases have seven inferred identities versus eight reference identities, so a one-to-one assignment necessarily leaves a reference identity uncovered. The subsequent count-only intervention is reported separately below; this initial attribution alone did not establish that count correction would restore identity. Existing activity detection is insufficient to preserve a separate session identity in these cases. A future recovery system should distinguish missing activity from missing identity, and verify reassignment as well as recovered audio. The VAD attribution alone does not distinguish embeddings, cluster merging, estimated counts, or assignment ambiguity. It establishes neither intelligible words nor successful extraction. Supporting files: sc_miss_mechanisms/summary.json, sc_speaker_vad_attribution.jsonl and sc_missed_speaker_vad_attribution.csv. This is post-hoc component analysis, not full MCA or a new-method result.')
def mmau_full_evidence(r):
 s=json.loads((ROOT/'results/metrics/mmau_direct_full/summary.json').read_text())
 r.flow.append(PageBreak());r.h('RAISE DIRECT component: public MMAU test-mini')
 lo,hi=s['strict_ci95_audio_hash_bootstrap']
 r.p('Setup: all 1,000 public test-mini questions, exact match between pinned author Git and Hugging Face question/choice/answer fields. Same original Qwen checkpoint, frozen prompt and greedy decoding as MMAR; no MMAR outcomes tune this protocol. This partition is distinct from the 9,000 test questions whose answers are withheld. The RAISE paper does not specify its MMAU partition/revision.')
 r.p(f"Frozen primary option-policy accuracy {s['strict_correct']}/1,000 ({pct(s['strict_accuracy'])}); {s['invalid_answers']} format-invalid answers count as incorrect. The unchanged author scorer gives {s['correct']}/1,000 ({pct(s['accuracy'])}), including {s['author_credited_invalid_answers']} raw answers rejected by the option parser. The author scorer additionally credits {s['author_credited_wrong_valid_options']} incorrect valid options. Both metrics use identical retained outputs; there is no post-hoc repair. Primary-policy conditional 95% audio-hash-cluster interval [{pct(lo)}, {pct(hi)}], {s['audio_hash_clusters']} unique waveforms. Underlying video/speaker lineage is unavailable, so this interval may understate dependence. The explicit 30 s frontend crops {s['truncated_items']} clips, discarding {s['total_discarded_seconds']:.3f} s. Full decoded durations and retained sample counts are saved. Thirteen original category values are singleton lists; grouping uses their sole label while preserving the original annotation. For 38 MP3-encoded assets, header duration estimates differ slightly from decoded length; actual decoded samples control cropping and timing, and the full audit is saved.")
 r.fig('mmau_direct_public_partition')
 r.p(f"Warm inference {s['warm_seconds']:.2f}s, model loading {s['model_load_seconds']:.2f}s; median per-question {s['warm_latency_quantiles_seconds']['0.5']:.3f}s, peak allocated GPU {s['peak_gpu_allocated_bytes']/2**30:.3f}GiB. The unchanged author script uses the actual model_output field, despite a different README field name; all 1,000 records have that key. Independent local and original-script scores are retained.")
 r.p('Interpretation: this closes the public-partition DIRECT execution gap. It does not establish RAISE tool gains, the hidden-test score, audio hallucination labels, or multi-speaker recovery. Supporting artifacts: mmau_direct_full/summary.json,author_scoring.log,all question predictions and pinned audio checksums. Original generator/extractor access is now approved and actual component execution is described in the follow-up; router authentication, full-agent evaluation and original prompting details remain unresolved. Local inference-plan isolation does not establish that foundation-model pretraining excluded these public clips; that overlap was not audited.')

def five_sample_evidence(r,research=False):
 s=json.loads((ROOT/'results/metrics/arraydps_five_trials/summary.json').read_text())
 by={row['action']:row for row in s['aggregate']};m=by['mixture_ML'];o=by['lexical_oracle'];v=s['seed_summary']
 r.flow.append(PageBreak());r.h('Diagnostic observation — Five samples and mixture-only selection' if research else 'ArrayDPS fixed-five-sample and maximum-likelihood evaluation')
 r.p('Research question: does the original five-sample selection procedure overcome the one-trial failure? Setup: the same ten frozen LibriCSS development segments, original EMA prior and released-code effective 400-step settings. Seed 2026 outputs are retained; seeds 2027–2030 add 40 actual runs. Exact original FCP reference-channel mixture SNR selects one of five outputs, committed before new ASR grading. No GT stopping or retry selection is used.')
 r.p(f"Quantitative evidence: five-seed pooled cpWER mean {pct(v['cpWER']['mean'])}, sample SD {100*v['cpWER']['sample_std']:.2f} points; ORC-WER mean {pct(v['orcWER']['mean'])}, SD {100*v['orcWER']['sample_std']:.2f} points. Mixture-ML cpWER {pct(m['cpWER'])}, ORC-WER {pct(m['orcWER'])}; new/lost timed phrases {m['new_correct']}/{m['lost_correct']}. The post-hoc lexical oracle reaches cpWER {pct(o['cpWER'])}; mixture selection is lexically suboptimal on {s['selected_not_lexical_best']}/10 segments.")
 w=s['within_mixture_five_sample_aggregation']['cpWER']
 r.p(f"Aggregation check: Sec.4.2 describes within-mixture five-sample mean/SD averaged across mixtures, which differs from corpus-pooled seed SD. For this lexical diagnostic, the unweighted mean of per-segment cpWER means is {pct(w['mean_of_case_means'])}; mean within-segment SD is {100*w['mean_of_case_std_ddof0']:.2f} points with ddof=0 and {100*w['mean_of_case_std_ddof1']:.2f} with ddof=1. Both conventions are retained because the paper does not specify ddof. None of these quantities reproduces its SDR/SI-SDR table.")
 r.fig('arraydps_five_sample_selection');r.fig('arraydps_mixture_selector_regret')
 r.p(f"Compute: mixture selection requires all five generations, totaling {m['sampling_seconds']:.2f}s, plus {m['selected_output_asr_seconds']:.2f}s ASR for the chosen outputs. Measured sampling-plus-ASR RTF is {m['measured_sampling_plus_asr_RTF']:.2f}. This excludes model loads, selector I/O and candidate detection. All-five-output ASR is evaluation overhead, not a claimed deployed cost. CPU ASR overlapped sampling, so this is not an isolated latency comparison.")
 r.p('Interpretation: reconstruction consistency and lexical fidelity must be checked separately. Any observed selector regret motivates evaluating candidate verifiers, not assuming that reconstruction SNR certifies speech correctness. Existing-method insufficiency remains limited to this released-code, cross-dataset experiment. No aligned clean references exist here, so the lexical oracle is NOT the paper\'s SDR A-Max. Sample SD describes five algorithm seeds; a population CI is not estimable from one parent. Supporting artifacts: arraydps_five_trials/summary.json, 160 utterance-action records, all 50 waveform pairs and per-segment selection hashes. This is not SMS-WSJ reproduction or speaker discovery.')

def mmar_full_evidence(r):
 s=json.loads((ROOT/'results/metrics/mmar_direct_full/summary.json').read_text())
 r.flow.append(PageBreak());r.h('RAISE DIRECT component: all original MMAR questions')
 r.p('Research question: what does the original reasoning backbone achieve under one frozen DIRECT prompt? Setup: original Qwen2-Audio-7B-Instruct weights, all 1,000 author MMAR audio-question pairs, exact audio_path mapping (46 IDs differ from filenames). Audio and metadata are pinned and hashed. The inference plan excludes answers, reasoning, cues and rubrics; grading begins only after all predictions are finalized. One earlier debug fixture is disclosed.')
 lo,hi=s['strict_ci95_source_bootstrap']
 r.p(f"Frozen primary option-policy accuracy {s['strict_correct']}/{s['items']} ({pct(s['strict_accuracy'])}), 95% video-source-cluster interval [{pct(lo)}, {pct(hi)}] over {s['source_clusters']} sources. The unchanged author scorer gives {s['correct']}/{s['items']} ({pct(s['accuracy'])}). All {s['invalid_answers']} format-invalid responses count as incorrect under the primary policy; the author scorer credits {s['author_credited_invalid_answers']} of their unmodified raw texts. It also credits {s['author_credited_wrong_valid_options']} incorrect valid options; its token-set rule can equate opposite directions such as 'far to near' and 'near to far'. All disagreements and a full metadata choice-collision audit are retained. This scoring difference must not be attributed to audio reasoning. Excluding the previously exposed fixture, primary/author correct counts are {s['excluding_prior_debug_item']['strict_correct']}/{s['excluding_prior_debug_item']['correct']} out of 999. Seventeen clips exceed 30 seconds; the explicit prefix crop matches the official fixed-length frontend and discards {s['total_discarded_seconds']:.3f} s in total. Long-clip subgroup scores are saved separately.")
 r.fig('mmar_direct_full_accuracy')
 r.p(f"Warm inference totals {s['warm_seconds']:.2f}s, model loading {s['model_load_seconds']:.2f}s, median question latency {s['warm_latency_quantiles_seconds']['0.5']:.3f}s, peak allocated GPU memory {s['peak_gpu_allocated_bytes']/2**30:.3f}GiB. CPU offload, complete device map and per-question runtime are recorded. FLOPs and full-agent route costs remain unmeasured.")
 r.p('Interpretation and limits: the primary invalid-answer policy was frozen before inference; the separate author-score interpretation was documented after observing response formats, before aggregate grading. Category differences describe audio-reasoning questions, not missed speakers. The clips lack speaker activity/DOA labels, and no claim about overlap-induced failure follows. The prompt is reconstructed, not an original RAISE author template. Foundation-model pretraining overlap with these public clips is unknown; local answer-key isolation is not a pretraining-contamination guarantee. The original scorer is executed unchanged after exact letter-to-choice conversion. At this DIRECT evaluation stage, gated generator/extractor access and router authentication prevented full-agent evaluation. Both weight accesses have since been authorized; the follow-up section reports actual Stable Audio generation, the candidate-format failure and subsequent extraction status. Full-agent and model-variant accuracy remain unmeasured. Supporting files: mmar_direct_full/summary.json, author_scoring.log, 1,000 retained question records and waveform checksums.')

def adaptation_prior_evidence(r,research=False):
 s=json.loads((ROOT/'results/metrics/mca_estimated_nsd_dev/summary.json').read_text())
 r.flow.append(PageBreak())
 r.h('Diagnostic hypothesis — Adaptation-prior contamination' if research else 'Estimated NSD and MCA adaptation-prior equations')
 r.p('Research question: do Eqs.10–13 produce clean adaptation audio? Setup: two predeclared LibriCSS0L/OV40 dev recordings; estimated SC initialization, actual Kaldi i-vectors, original NSD network and guided-cACGMM masks. The531 SC-checkpoint tensors are not verified independent RTM weights. Standalone800-frame/100-hop NSD windows are combined with DCF top-four selection and real training-bank padding: a qualified component adapter, not released MCA inference.')
 r.p('Equation correspondence: average posteriors before threshold0.2. Exact sample partitions preserve the45s half-hop offset; midpoint decision cells and NSD threshold0.5 are disclosed local choices. Eq.13 removes NSD overlap. Missing NSD tails are excluded. Quality auditing freezes the initial SC identity mapping; GT never enters inference.')
 r.table(['Condition / stage','Correct solo speaker-s','Overlap speaker-s','Wrong-ID / silence speaker-s','Solo precision'],[
  [x['condition']+' / '+('Eq.10–11' if x['stage']=='frequency_mean' else '+ Eq.13'),f"{x['correct_solo']:.3f}",f"{x['target_present_overlap']:.3f}",f"{x['wrong_identity']:.3f} / {x['silence']:.3f}",pct(x['solo_precision'])] for x in s['quality']],[105,105,90,105,88])
 r.p('Quantitative evidence: OV40 overlap precision29.23%, recall2.21%; the clean-solo fraction changes68.00% to68.44%. The gate removes1.96925s of correct solo speech and3.37475s of target-present overlapping speech;125.654441s of target-present overlap and14.183312s of wrong-identity speech remain. In0L, NSD falsely marks113.29s as overlap. Candidate intervals are often short, with per-speaker median0.104–0.336s. Their existence does not validate the paper\'s ten-segment adaptation recipe.')
 r.fig('mca_adaptation_prior_quality')
 r.p(f"Supporting data: {s['utterance_records']} utterance records,{s['candidate_segments']} candidate audits; mca_estimated_nsd_dev/summary.json and docs/mca_adaptation_prior.md. Masks, coverage, padding IDs, hashes, commands and separately scoped costs are retained.")
 r.p('Interpretation: these outputs are not verified clean adaptation audio. Identity correctness alone does not exclude overlap. Design hypothesis: verify identity and solo-speech purity before self-training. Existing-method insufficiency is unproven: original RTM weights and segmentation policy remain unresolved. Limitations: one parent, qualified decoder/timing, uncertain SC-branch training history, no adapted-model or acoustic-fidelity result. This is not a general Observation about MCA.')
def sc_component_evidence(r,research=False):
 sc=json.loads((ROOT/'results/metrics/initial_clustering_analysis/summary.json').read_text())
 sp=json.loads((ROOT/'results/metrics/mca_estimated_spatial_dev/summary.json').read_text())
 test=next(x for x in sc['aggregate'] if x['split']=='test')
 r.flow.append(PageBreak())
 r.h('Observation 13 — Short speech is disproportionately missed by the cited initializer' if research else 'Estimated initial diarization: complete LibriCSS component evaluation')
 r.p('Research question: which speakers and utterances does the actual estimated-initialization component miss? Experimental setup: the archived ESPnet LibriCSS recipe referenced by DCF-DS, its specified Kaldi model 0012, original WebRTC VAD and NME clustering. All 6 development and 54 test recordings run on original channel 0 without reference activity or a supplied count. The selected archived commit is pinned; the paper did not identify its historical commit. This is the predecessor initializer, not full MCA-DCF-DS. Its settings were unchanged before test inference; earlier independent project experiments had already exposed these recordings.')
 r.p(f"Quantitative evidence: {test['reference_utterances']:,} test utterances and {test['reference_speaker_instances']} speaker-recording instances across nine parent sessions. Pooled DER {pct(test['DER'])},95% parent-bootstrap interval[{pct(test['DER_ci_low'])},{pct(test['DER_ci_high'])}]; MI {pct(test['MI'])},FA {pct(test['FA'])},CF {pct(test['CF'])}. Count MAE{test['count_MAE']:.3f},exact{test['exact_count_recordings']}/54; inferred 7/8/9 speakers in 9/35/10 recordings. Exact-zero and recall <5% speaker misses both 9; utterance misses 301. CPU wall time{test['CPU_seconds']:.3f}s including cache/process startup,RTF{test['CPU_RTF']:.5f}. All 60 real outputs independently agree with NIST speaker-time scoring within0.01s native printing precision.")
 r.p('All 9 missed speaker instances have less than 60 s speech:2/20 below 30 s and 7/119 at 30–60 s, versus 0/293 at 60 s or longer. Utterance misses occur in80/289 below 2 s (27.68%) and28/1425 at 5–10 s (1.96%). These durations describe the actual cohort; they are not learned decision thresholds. Supporting data: sc_initializer_sessions.csv,sc_initializer_duration_misses.csv,5,023complete dev/testutterance records,initial_clustering_analysis/summary.json.')
 r.fig('sc_initializer_overlap_count');r.fig('sc_initializer_duration_misses')
 r.p('Interpretation / insufficiency: the cited single-track initializer has observed low-activity misses and cannot represent overlap by construction. Supplying only its discovered global IDs to later components cannot introduce a completely absent identity. Implication for system design: separately evaluate new-identity discovery and recovery of omitted utterances from already enrolled identities; a count estimate alone does not establish complete coverage. Limitations / alternatives: nine test parents, one model component,noncausal duration association,possible embedding/VAD/overlap confounding. All true counts are 8, so no true-count scaling claim is possible. These results do not establish that trained MCA,BeyondDER or SpatialNet fail similarly.')
 r.h('Observation 14 — Estimated-prior spatial refinement recovers activity while adding false alarms' if research else 'Estimated-prior spatial refinement and measured recovery risk')
 r.p('Research question: can spatial refinement recover actual initializer misses, and what harm accompanies it? Experimental setup: the predeclared 0L/OV40 development recordings, original 7 channels,estimated SC initialization,13 original WPE/cACGMM 90 s/45 s windows per recording,then literal author MATLAB VAD. This remains the cited predecessor VAD; it differs from MCA Eq. 10 frequency-mean thresholding and uses the earlier SC-initialized path rather than Figure1(c) NSD initialization, and does not execute adaptation/KD. No GT activity enters inference. Recovery uses the initial evaluation identity mapping frozen before refinement; independent optimal mappings are used only for conventional DER.')
 r.table(['Condition','DER before / after','Recovered initial miss','FA speaker seconds before / after','Additional wall time'],[
  [x['condition'],f"{pct(x['before_DER'])} / {pct(x['after_DER'])}",f"{x['recovered_activity']} / {x['initial_misses']}",
   f"{x['before_false_alarm_seconds']:.3f} / {x['after_false_alarm_seconds']:.3f}",f"{x['cost']['additional_wall_seconds']:.3f}s"] for x in sp['comparisons']],[55,110,95,135,98])
 r.p('Quantitative evidence: OV40 recovers 8/14 initial misses under recall <5% before and >=50% after; 6 remain unrecovered. No initially >=50% utterance falls below50%, but false-alarm speaker-time grows 2.601→43.559 s. A zero count under this particular utterance-damage criterion therefore does not mean harmless output. The two stages retain the same optimal identity mapping in these recordings. Supporting data: 158 paired utterance records,full posterior artifacts,estimated_spatial_recovery_damage,and the actual waveform/STFT/GT/prediction timeline sc_qualitative_failure with its selection rule and raw arrays.')
 r.fig('estimated_spatial_recovery_damage')
 r.p('Interpretation / insufficiency: activity recovery and excess detected speaker-time coexist. Aggregate DER improvement or a coarse utterance-retention check cannot establish safe recovery. Implication for new system design: test over-detection and identity/lexical consistency independently of coverage gain; this motivates verification as a hypothesis, not a completed verifier. Limitations / alternatives: two development conditions share one parent,so no population confidence interval is estimated; no ASR,source-quality or adjudicated acoustic-artifact measure; added cost includes GPU startup/posterior IO but not ASR,FLOPs or measured device-wide peak. Inherited speaker slots cannot create missing identities. No conclusion about model complementarity or scheduling follows from one spatial action.')
 r.p('Source audit,algorithm-to-code map,checkpoint hashes,version differences and executed commands: docs/sc_initializer.md. The full seven-model and full A–E objectives remain incomplete despite this completed component evaluation.')
def locata_contract_evidence(r):
 r.flow.append(PageBreak())
 r.h('Original-task PhaseCoder evaluation: unresolved input / label contract')
 r.p('This is a reproduction diagnostic, not an additional research Observation. The official LOCATA final release now supplies measured ordered microphone positions and source labels. All424selected archive members (2,036,503,423bytes) pass CRC/SHA256 verification. All31public NAO task1/2recordings ran through the unchanged95-leaf checkpoint:771complete250msframes, first8channels, jointly resampled48to16kHz. The paper states30recordings; no public file was removed to match that count. GT angles follow the same global Cartesian frame as the measured microphone coordinates, rather than incorrectly mixing native LOCATA array-local angles with global predictions.')
 r.p('The protocol was fixed before scoring: infer silence as well as speech; use official propagation-delay-adjusted array VAD for scoring only; count last-class abstentions as wrong; retain both Appendix-B/README endpoint-inclusive and Colab endpoint-exclusive unsigned azimuth grids. There are540majority-VAD speech frames (81dev/459eval). Both frozen unsigned-grid variants give0%Acc@10. The original8-channel model emits no-source on74/81dev and389/459eval speech frames. Those unsuccessful results remain saved. They are not evidence that the published system itself cannot localize, because exact training label and amplitude conventions are unresolved.')
 r.p('Four separately declared inference-time ablations cover the same31recordings/771frames: first2,first4,full12,and zero microphone positional encoding with8channels. Two/twelve microphones are outside the trained3–8range; zero-MPE still retains multichannel phase/magnitude. No profile is called a retrained no-spatial baseline. One channel is excluded because the original centered spherical MPE divides by its zero radius. Original MPE expansion also repeats each microphone over frames despite frame-major audio flattening; the unmodified released behavior is retained, since the actual checkpoint training code is unavailable.')
 r.p('The initial post-hoc, dev-only diagnosis tested one shared scalar gain per retained recording and an unverified signed[-180,180]grid motivated by the range of Appendix-B atan2. Original-gain signed decoding gives6/81correct with74abstentions. Shared-gain unsigned decoding stays0/81. Combining shared gain and signed decoding gives66/81correct(81.48%),3abstentions,and conditional nearest-source MAE7.54degrees on78nonabstainingframes. This supports a contract-mismatch hypothesis, not an unbiased held-out improvement, a verified original recipe or a new model. A subsequent frozen exploratory transfer to all evaluation recordings is reported in the following section; it does not replace these original outputs.')
 r.fig('phasecoder_locata_contract_diagnostic')
 r.p('Independent SciPy/SoundFile readers agree sample-for-sample; joint resampling equals identical filtering of each channel, with original channel order preserved. Signed elevation and zenith GT plus all18probabilities are saved, but physical elevation error is withheld because label bounds are not released. Distance errors retain both explicitly qualified decoding alternatives. Full frame records, raw probabilities, checksums, protocol locks and the failed original outputs are in phasecoder_locata/ and phasecoder_locata_ablation/. The exact equation/code map and source audit are in docs/phasecoder_locata.md.')
 cost=json.loads((ROOT/'results/metrics/phasecoder_locata/cost_microbenchmark.json').read_text())
 r.p(f"Isolated warmCPU batch1features+model median {1000*cost['features_plus_model']['median_seconds']:.3f}ms per real250ms/8channel input,20synchronized repeats. XLA HLO estimates{cost['model_HLO']['flops']:,.0f}model operations and{cost['feature_HLO']['flops']:,.0f}feature operations. These are compiler estimates and microbenchmark timings; I/O,resampling,evaluation and GPU memory are excluded. Earlier ablation wall times overlapped initial plotting work and are not a controlled speed ranking. Original VAD/matching,30-recording subset,RSL split and input/label conventions remain required for an exact paper-table reproduction.")


def main():
 dataset=json.loads((ROOT/'results/manifests/summary.json').read_text());array=json.loads((ROOT/'results/metrics/arraydps_pilot_summary.json').read_text())
 features=pd.read_csv(ROOT/'results/tables/spatial_feature_diagnostic.csv');comp=pd.read_csv(ROOT/'results/tables/feature_success_heatmap.csv');subset=pd.read_csv(ROOT/'results/tables/channel_subset_diagnostic.csv');pair=pd.read_csv(ROOT/'results/tables/arraydps_paired.csv')
 recovery=json.loads((ROOT/'results/recovery_oracle/pilot_summary.json').read_text())
 budget=pd.read_json(ROOT/'results/recovery_oracle/pilot_budget_results.jsonl',lines=True)
 fullphase=json.loads((ROOT/'results/metrics/phasecoder_full_probe/summary.json').read_text())
 recipe=json.loads((ROOT/'results/metrics/arraydps_recipe_comparison/summary.json').read_text())
 mcafull=json.loads((ROOT/'results/metrics/mca_author_full_vad/summary.json').read_text())
 guidance=json.loads((ROOT/'results/metrics/arraydps_guidance_comparison/summary.json').read_text())
 guidance_evidence='; '.join(f"{x['profile']} cpWER {pct(x['cpWER'])}, ORC-WER {pct(x['orcWER'])}, new/lost timed phrases {x['new_correct']}/{x['lost_correct']}, warm RTF {x['warm_processing_RTF']:.3f}" for x in guidance['aggregate'])
 guidance_paired=guidance['paired']['cpWER']
 guidance_evidence+=f". Paired cpWER improves/worsens/ties on {guidance_paired['improved']}/{guidance_paired['worsened']}/{guidance_paired['tied']} segments"
 recipe_labels={'raw':'Raw channel0','released':'Released code','paper_parameters':'Paper parameters','paper_c2':'Qualified C.2'}
 recipe_rows=[x for x in recipe['aggregate'] if x['action'] in recipe_labels]
 recipe_evidence='; '.join(f"{recipe_labels[x['action']]} cpWER {pct(x['cpWER'])}, ORC-WER {pct(x['orcWER'])}, new/lost timed phrases {x['new_correct']}/{x['lost_correct']}" for x in recipe_rows)
 fp={ (x['split'],x['feature']):x for x in fullphase['feature_summary']}
 pc={x['split']:x for x in fullphase['paired_complementarity']}
 en={ (x['split'],x['feature']):x for x in fullphase['enrolled_only_summary']}
 td=pc['test']['PhaseCoder_minus_IPD']
 phase_test_evidence=(f"Test PhaseCoder {fp['test','PhaseCoder']['correct_count']}/12778 ({pct(fp['test','PhaseCoder']['mean'])}), IPD {fp['test','IPD']['correct_count']}/12778 ({pct(fp['test','IPD']['mean'])}). Paired difference {100*td['mean']:.3f} points, 95% meeting-cluster interval [{100*td['ci_low']:.3f}, {100*td['ci_high']:.3f}]. Phase-only {pc['test']['phase_only']}, IPD-only {pc['test']['ipd_only']}, both {pc['test']['both']}; oracle union {pc['test']['union']}/12778 ({pct(pc['test']['union']/12778)}).")
 result_root=ROOT/'results/metrics'
 steering=sum(json.loads(p.read_text())['recordings'] for p in (result_root/'replay_steering_choice').glob('*/summary.json') if p.parent.name!='all')
 rsl_dir=result_root/'phasecoder_rsl_test'
 rsl_path=next(rsl_dir/name for name in ['whole_test_directory.json','gain_pre_reset36/summary.json','gain_first12/summary.json'] if (rsl_dir/name).is_file())
 rsl_n=json.loads(rsl_path.read_text())['recordings']
 partials='8, 100 and 1,000' if (result_root/'spatialnet_thousand_updates_libricss/first/summary.json').exists() else '8 and 100'
 trained_demos=' Published trained audio scored on nine LibriCSS test examples and ten real REVERB examples.' if (result_root/'spatialnet_author_reverb/summary.json').exists() else ''
 full_small=' The complete 4,479-utterance LibriCSS test split was evaluated at 1,000 updates.' if (result_root/'spatialnet_thousand_updates_libricss/all/summary.json').exists() else ''
 base=[
  ('Beyond DER','Three local TA objectives and one EDA model, each with 150 epochs and 183 test recordings. Original-corpus transfers include AMI, VoxConverse, RAMC, AISHELL-4 and AliMeeting.','Original 80,000-hour pretraining, training details and complete original benchmark tables.'),
  ('MCA-DCF-DS','60 LibriCSS initializations, 25,026 adaptation mixtures, 7-channel MC training pilot, MVDR and a six-scene mask/covariance comparison.','Independent RTM model, original teacher and MC training, NOTSOFAR initialization and five-epoch adaptation with KD.'),
  ('SpatialNet',f'132,553 source FLACs verified. Native mixer checks and original Kaldi on 54 test utterances at {partials} updates. Separate live confidence policy on 54 additional utterances.'+trained_demos+full_small,'Completed Small and Large training and original task-specific tests. The million-update local budget is an explicit experimental choice.'),
  ('PATSE',f'TIGER-Large with DOA conditioning, 28-update pilot. All 260 speaker-disjoint physical replays with measured delay conditioning. Matched Eq. 7 ASR on {steering} recordings in completed overlap strata.','Original 50 h/6 h supervision and trained checkpoint, complete PT/FT and original LibriReplay and TEIDAN scores.'),
  ('PhaseCoder',f'95 official pretrained JAX tensors, 31 LOCATA recordings and {rsl_n} original RSL test recordings with verified microphone order.','Physical output-label and amplitude conventions, elevation range and original evaluation protocol.'),
  ('ArrayDPS','Original prior, 400-step LOCATA evaluation on all 15 static multisource recordings. Five published SMS-WSJ examples independently rescored.','Original WSJ-derived test mixtures, reference images and remaining paper-to-code differences.'),
  ('RAISE','Original Qwen DIRECT on 2,000 public questions. Four-reference IMAGINE and SAM-Audio EXTRACT component runs.','Original prompts, verifier settings and paid semantic router for complete agent evaluation.')]

 r=Report('evaluation_report','Baseline Reproduction Audit and Evaluation Report')
 if Path('results/logs/hour_scale_training_policy.json').exists():
  r.p('Training-time audit, 22 November 2026. The published PhaseCoder encoder took 14 days plus 17 hours on eight TPU v5p accelerators. This study loads its released weights. The SpatialNet authors did not report a LibriCSS stopping epoch or total training time. The 100-epoch SMS-WSJ-Plus example cannot establish their LibriCSS compute budget. Both local million-update plans and the full synthetic-corpus expansion have been removed from automatic execution. The paired local MCA training comparison has a one-hour wall-clock ceiling; original held-out inference and scoring continue.')
 r.p('Evidence register updated 22 November 2026. **Full original-paper reproductions completed: 0 of 7.** The deliverable contains actual code, logs, data manifests, formula tests and measured diagnostics. Missing trained systems and unexecuted A–E combinations are explicitly retained. No published paper score has been inserted as a locally measured result.')
 r.h('1. Experimental setup and dataset characteristics')
 r.p('Ubuntu workspace: /home/yereum/proj/multi-speaker/own/baseline. GPU: one NVIDIA GeForce RTX 5080, 16 GB. Separate Python 3.11 environments isolate CPU analysis, CUDA PyTorch and JAX/NNX; a pinned Conda environment supplies native Kaldi. Exact dependency inventories and upstream commits are in results/logs/reproducibility.json and environment_*.lock.txt. Seed 2026 is recorded; bitwise cross-hardware reproducibility is not assumed.')
 r.table(['Dataset / split','Sessions','Recordings','Channels','Annotated utterances'],[[f"{x['dataset']} / {x['split']}",x['sessions'],x['recordings'],str(x['channels']),x['utterances']] for x in dataset],[118,48,62,105,160])
 r.p('Counts describe the actual local release before UEM clipping. There are 90,922 scored GT utterance characteristic records. LibriCSS uses only 60 raw full arrays; thousands of overlapping crops are excluded. Its eight-channel clean stems are sources, not microphones. MCoRec is mono; its evaluation labels are missing. NOTSOFAR stacks seven mono files only according to devices.json, rejecting incomplete devices. WOLF has 282 individual mono files. The author paper confirms synchronization, enabling additional eight-channel views for 14 local games. The updated manifest and follow-up spatial measurements preserve original channel numbering. Speaker-time annotations and an official split remain unavailable. Raw audio is unchanged.')
 r.p('LibriCSS parent session 0 is development and sessions 1–9 are test. NOTSOFAR and MCoRec retain local release splits. Multiple devices/mini-sessions are grouped by shared meeting/parent for leakage and uncertainty. DOA, distance, movement, SNR, RT60 and aligned clean reference information are not fabricated. See docs/datasets.md for exact adapters and limitations.')
 r.p('The published Lhotse v1.29.0 speaker-to-clean-stem map now matches all 60 local LibriCSS sessions. Every clean file is one second shorter than its raw array recording. In 192 development solo windows, raw-versus-clean correlation peaks vary from -88.56 to +8.38 ms. These are diagnostic estimates, not verified alignment labels. The stems are clean playback sources, not reference-microphone source images; naive sample-aligned SI-SDR/SDR is therefore withheld.')
 r.fig('dataset_characteristics')
 r.p('Source-disjointness qualification for all LibriCSS results: the official session split shares430 source-utterance IDs and31 speakers between dev and test;946 test utterances reuse dev source IDs. Parent-session bootstrap intervals condition on this released corpus, not independent underlying speech or unseen-source generalization. Exact audit: results/metrics/libricss_source_reuse.json. No frozen settings or predictions were changed.')
 r.h('2. Baseline reproduction results')
 r.table(['Baseline','Executed or implemented','Still required'],base,[82,185,226])
 r.p('Equation–code correspondence, architecture/tensor interfaces, training and inference requirements, cited predecessors, official-code differences and unresolved parameters are written individually in docs/specs/*.md. Baseline directories contain independent validation/inference instructions and machine-readable status.json. A component test is not an end-to-end trained baseline.')
 phase=json.loads((ROOT/'results/logs/phasecoder_smoke.json').read_text())
 r.p(f"PhaseCoder restored {phase['loaded_checkpoint_leaves']} published checkpoint leaves and produced finite azimuth/distance/elevation/embedding arrays for an official-geometry synthetic 250 ms input. Shape: [1,33,129,8], output dimensions 38/13/18/256. Warm CPU model call: {phase['warm_model_seconds']*1000:.2f} ms. This is a checkpoint/shape test, with no localization accuracy claim. SpatialNet instantiated its official 1,191,092-parameter default architecture and passed CPU/CUDA finite-output tests; its random-weight timing is excluded from performance comparisons.")
 r.p('Beyond DER now contains full-size EEND-TA and EDA reconstruction networks, waveform frontend, split-checked fine-tuning loop, session decoder and top 10 validation-checkpoint averaging utility. CUDA forward/backward/optimizer tests cover both heads; a real 30 s MCoRec train excerpt also produces a finite update. These are software validation, not original pretraining, convergence or diarization accuracy. Frontend, padding, PIT domain and clip-norm choices remain explicit reconstruction differences.')
 r.p('The public single-channel DCF checkpoint was located on Hugging Face and 531 NSD tensors load strictly into the original NSD-MS2S source. The 7-channel MC separator passes forward/backward, but its inherited Conformer configuration is not verified as the target MC model. The author CHiME-8 refinement and JSALT synthesis repositories were also located. Author WPE+guided cACGMM executed on real 90 s / 7-channel audio with explicit GT initialization; posterior [9, 5628, 513] is finite/normalized. Independent CPU/GPU cACGMM parity differs by at most 4.36e-13; STFT reconstruction by 8.33e-17. This early oracle component check did not establish MCA DER. The later follow-up executes the full spatial equation path with estimated NSD initialization; independent RTM/adaptation training remain absent.')
 r.p('Native Kaldi5.5.1172 and the original NSD extractor now produce actual40-dimensional FBANK and100-dimensional i-vectors from MCoRec dev session_56 (377.6 s, four actual speakers). GT activity/identities explicitly condition this component test. The10ms NSD frontend yields37,758frames and399windows; zero-collar overlap-including DER42.155%, MI9.286%, FA23.449%, CF9.420%, JER44.371% are execution/scorer checks, not faithful MCA or independent RTM-NSD performance. The known count cannot support a speaker-counting claim. All utterance-level records retain oracle provenance.')
 r.p('A fidelity audit found two important distinctions: original NSD returns logits, so the adapter now applies sigmoid; independent NSD uses10ms FBANK, whereas public DCF separates on16ms frames after resizing external NSD masks. Its internal NSD branch is bypassed in released inference. The531 tensors from the SC checkpoint are not established as the separately trained RTM model. Prior16ms diagnostics are retained as unconfirmed frontend variants, not paper ablations. Source hashes, PCM16-cache quantization error, Kaldi commands and corrections are preserved.')
 r.p('Real Qwen2-Audio-7B-Instruct DIRECT inference ran on the first annotated original MMAR archive clip selected before inference. It answered incorrectly (C versus reference B); one fixture gives no dataset accuracy. The initial full-agent attempt encountered gated-weight 403 responses. Both model accesses have since been authorized, and actual Stable Audio generation is complete; the follow-up section reports subsequent branch integration and remaining GPT-4o-mini authentication. Reconstructed prompts and RMS energy are disclosed differences. Full mode fails preflight rather than silently becoming DIRECT.')
 r.p('PATSE backbone validation now strictly loads all 838 published TIGER tensors and executes the original two-source mono network on real audio. It is not trained PATSE. Source inspection exposes a critical decoder constraint: simply changing the upstream source count to 1 makes its sum-to-one mask projection return the input mixture. The connected reconstruction now implements a separately initialized target head without that constraint and explicitly records unpublished spatial-attention choices; the follow-up section reports real-array validation.')
 r.h('3. ArrayDPS implementation audit and controlled ASR pilot')
 r.p('The published anechoic EMA checkpoint (SHA256 34e10fb3f9e3ac08a15e996a260c8def03063f9f822b8536fe3eebee5af54d24) and numerical sampler/FCP are used. An overlay removes only an unused import of absent FCP_V2. Every segment runs 400 steps. The exact released-code behavior differs from paper/README settings: sigma_min is 1e-4, S_churn is 5 because the CLI argument is not applied, hop 128, reference weight .3. The paper states 1e-6, 30, hop 64 and weight 1.3. The corrected adapter matches the effective released code and removes padding before the final FCP fit. The initial mixed-setting run remains archived under arraydps_overlap/SUPERSEDED.json, excluded from results below.')
 r.p(f"The cohort contains all ten prespecified eligible two-utterance overlap components in the development selection, {array['utterances']} reference utterances, {array['audio_seconds']:.3f} s total. Exactly two sources and segment boundaries are oracle inputs. Channels [0,1,2], fixed one trial, seed2026. This is a cross-dataset, short-segment pilot; neither SMS-WSJ reproduction nor continuous speaker discovery. Both conditions use identical Whisper-large-v3-turbo CPU-int8 settings, with official MeetEval cpWER and supplemental ORC-WER.")
 r.table(['Condition','cpWER','ORC-WER','Warm processing RTF','Peak separator GPU'],[[x['action'],pct(x['cpWER']),pct(x['orcWER']),f"{x['measured_processing_RTF']:.2f}",'CPU ASR' if x['peak_separator_gpu_GiB'] is None else f"{x['peak_separator_gpu_GiB']:.2f} GiB"] for x in array['aggregate']],[115,65,70,120,123])
 r.p(f"cpWER improves on {array['cp_improved_cases']} segments, worsens on {array['cp_worsened_cases']}, and ties on {array['cp_tied_cases']}. ORC-WER improves on {array['orc_improved_cases']} and worsens on {array['orc_worsened_cases']}. All cases belong to one parent session: a session-bootstrap confidence interval is undefined. cpWER structurally penalizes the raw single ASR stream for merging speakers, so ORC-WER is also shown. Neither metric is a session-level speaker miss count. Error rates can exceed 100% due to insertions.")
 r.fig('arraydps_asr_paired');r.fig('arraydps_compute_pilot')
 r.p('Warm processing cost includes actual preprocessing, separator/postfilter and ASR, but excludes oracle candidate construction, scoring and disk writes; cold loads are separate CSV columns. It is not an end-to-end recovery-scheduler RTF. FLOPs are unmeasured. Mixture reconstruction SNR is only additive acoustic consistency, not SI-SDR or a hallucination check. Clean playback alignment and the target convention remain unverified, so SI-SDR/SDR are withheld.')
 r.h('3.1. Paper-setting and qualified algorithm sensitivity')
 r.p('Two additional complete400-step conditions run on all ten frozen segments: the four paper hyperparameters together, and a qualified AppendixC.2 reconstruction with separately normalized array/reference gradients. The latter follows prose for the IVA filter branch because Algorithm2 prints the reverse; uses i+1 for the second Heun score; skips terminal zero-noise division; removes the SNR gate and IVA amplitude normalization. Original FCP stabilizers remain. These explicit resolutions are not an assertion of exact paper-table reproduction. The same ASR checkpoint/settings and identical repeated raw transcripts were checked. Logs preserve the initial pandas binary-compatibility failure and its local environment repair.')
 r.table(['Condition','cpWER','ORC-WER','Warm RTF','New / lost phrases'],[[recipe_labels[x['action']],pct(x['cpWER']),pct(x['orcWER']),f"{x['warm_processing_RTF']:.3f}",f"{x['new_correct']} / {x['lost_correct']}"] for x in recipe_rows],[133,65,70,75,150])
 r.fig('arraydps_recipe_sensitivity')
 r.p('Three recipe rows are three conditions of one model. Their multiple simultaneous changes prevent single-factor causal attribution. The existing development outcomes were already observed; these sensitivity conditions were frozen before their own inference. One parent session still precludes a session-bootstrap interval. Per-case source resolutions and actual400first/399secondscore evaluations are retained. A later audit also identified clipping: released/four-parameter profiles retain coordinatewise gradient clipping at1 after computing the shared norm; C.2 does not clip. This additional difference is now documented without changing completed outputs.')
 r.p('Qualified C.2 cpWER72.37% is slightly below raw74.56%, while ORC-WER71.49% is above raw26.32%. It recovers zero new complete timed phrases. Consequently neither blanket degradation across every metric nor successful missed-speaker recovery is supported. The four-parameter profile includes a907.69% ASR outlier (118errors/13reference words); this actual outcome remains in pooled scores and figures. It is not adjudicated acoustic hallucination.')
 r.h('3.1.1. Controlled normalization follow-up')
 r.p('A further ten400-step runs isolate the guidance normalization expression relative to the four-parameter control: separate array/reference norms with the reference weight outside normalization. Original shared coordinatewise clipping attenuation,1e-6denominator, SNR/step gates, IVA scaling, filter switch, Heun indices and checkpoint remain unchanged. The unchanged clipping rule is evaluated on each condition\'s own trajectory, not numerically frozen gradients. This follow-up was motivated by observed development results; it is not held-out confirmation. Initial preflight rejection of clipping and the corrected configuration frozen before successful sampling are preserved.')
 r.p(guidance_evidence+'. Forty paired reference/condition records and both full ASR transcripts are saved separately from the expanded140-row recovery matrix.');r.fig('arraydps_guidance_ablation')
 r.h('3.2. Full-session author spatial postprocessing component')
 r.p(f"The original author's WPE/guided-cACGMM component now processes {mcafull['windows']} actual90s/45s windows spanning {mcafull['audio_seconds']:.6f}s with7channels and8explicitly oracle speaker slots. Literal MATLAB postprocessing is independently verified through Octave on1/2/3-window fixtures and3,000adversarial forward/reverse frames; activity is bitwise equal and RTTM identical. The full session produces {mcafull['utterance_records']} scored per-utterance records. These are component execution/scorer evidence, not MCA performance or unknown-speaker discovery.")
 r.p('The author predecessor VAD uses a fraction-of-bins threshold, unlike MCA Eq.10 frequency-mean thresholding. Its45.008s concatenation, unaveraged final window, fixed-bin crop and single-window truncation are preserved and disclosed. No neural checkpoint is fabricated for this statistical pipeline: provenance uses hashes of executed source and posterior files. Details and scoped numeric diagnostics are in mca_author_full_vad/summary.json and docs/reproduction_extensions.md. A separate Eq.12–13 correction allows different spatial and NSD speaker counts because only the overlap decision is shared.')
 r.h('4. Failure characterization and spatial effectiveness')
 r.p('The common scorer supports session-global identity assignment, exact-zero speaker misses, separate paper recall<5% misses, utterance mapped-recall misses, overlap-concurrency deficits, confusion and separately nullable ASR errors. No full trained target-baseline diarizer output exists yet. The cited estimated SC initializer and estimated-prior statistical spatial predecessor each cover all60LibriCSS recordings. Later observations include controlled count intervention and2/4/7channel ablations; the earlier two-recording pilot is retained separately. These component results extend A but do not complete full Experiment A. The transcript records of the ArrayDPS pilot must not be relabeled as diarization misses.')
 r.fig('spatial_feature_diagnostic')
 r.p('The feature probe uses 803 real development utterances: 264 from LibriCSS and 539 from six NOTSOFAR sessions. First-half solo speech provides oracle identities; at most two seconds from each second-half utterance are classified by cosine nearest prototype. Magnitude, IPD, ILD and normalized pooled SCM are compared, with actual 1/2/4/7-channel subsets. This is a supplemental within-session probe, not a trained baseline ablation or test-set generalization result. Missing source-location labels prevent angular analyses; missing task-matched trained weights prevent learned SpatialNet ablations.')
 r.p('A further controlled probe executes the original PhaseCoder checkpoint on 3,886 real 250 ms snippets from six NOTSOFAR dev meetings. The exact official coordinate function supplies nominal ordered geometry, but retains a TODO; it is not claimed surveyed. All five comparators use identical retained samples. On 539 second-half utterances, PhaseCoder identity accuracy is 52.69% and IPD 56.96%; the paired session-bootstrap difference is -4.27 percentage points (95% interval -6.55 to -1.94; only 6 clusters). PhaseCoder succeeds on 21 cases missed by IPD, while IPD succeeds on 44 missed by PhaseCoder. This is a mean-pooled-embedding identity diagnostic with oracle enrollment, not original DOA accuracy.')
 r.fig('phasecoder_nominal_geometry_probe')
 r.h('4.1. Frozen full-cohort spatial identity diagnostic')
 r.p('The original diagnostic settings were frozen before test inference and applied to every eligible NOTSOFAR meeting with a complete seven-channel device: dev36meetings/4,638probes and test129meetings/12,778probes. One device per meeting, identical retained samples across all five descriptors, unchanged checkpoint and classifier. Test meetings are disjoint from development; GT first-half solo enrollment is still supplied within each meeting. This is a cross-task identity diagnostic, not original localization or blind speaker discovery.')
 r.p(phase_test_evidence+' The test difference interval includes zero. The initial six-meeting dev gap therefore must not be presented as a confirmed test ranking.')
 r.fig('phasecoder_full_split_comparison');r.fig('phasecoder_full_complementarity')
 r.p(f"Enrollment exists for only {en['dev','IPD']['n']}/4638 development and {en['test','IPD']['n']}/12778 test probes. The closed-set classifier cannot predict absent identities. Primary scores include those failures. Supplemental post-hoc stratification among already-enrolled test targets gives PhaseCoder {pct(en['test','PhaseCoder']['mean'])} and IPD {pct(en['test','IPD']['mean'])}; the predictions are unchanged. Overlap associations are reported both before and after this restriction. This is a diagnostic-design limitation, not proof that the pretrained model cannot discover speakers.")
 r.fig('phasecoder_full_overlap')
 r.h('5. Restricted recovery oracle, compute and damage diagnostic')
 r.p('The same ten frozen development segments were processed by a separate cACGMM–Souden-MVDR diagnostic at2/4 / 7-channels,30 actual runs. This is not MCA-DCF-DS. It uses GT activity initialization, 20 unconstrained EM iterations, Hann 1024/256, no WPE, frequency-tied mixture weights, eigenvalue floor 1e-6, reference channel 0. It has more oracle information than ArrayDPS, so the following within-task table is not a fair learned-model ranking. All conditions share the same pinned CPU-int8 ASR.')
 r.table(['Action','cpWER','ORC-WER','Warm RTF','New / lost timed phrases'],[[x['action'].replace('oracle_cacgmm_mvdr_','Oracle MVDR '),pct(x['cpWER']),pct(x['orcWER']),f"{x['measured_RTF']:.3f}",f"{x['new_correct']} / {x['lost_correct']}"] for x in recovery['aggregate']],[150,63,65,65,150])
 r.p('Success requires a complete normalized reference phrase in one ASR stream, with both endpoints within 0.5 s of GT. This tests timed transcription, not session speaker identity, and does not certify absence of inserted words/artifacts. Raw ASR satisfies 5/20 references; 15 are candidates under this proxy. 4-channel MVDR newly satisfies 10, 7-channel 9, 2-channel 5, ArrayDPS 0. The union and best fixed each recover 10: unrestricted per-utterance oracle gap 0. One phrase is unique to 4 channels. Previously correct phrase losses are 1/1/1/5 for2/4 / 7-channels/ArrayDPS.')
 r.fig('recovery_pilot_success_matrix');r.fig('recovery_pilot_complementarity')
 r.p('Costs are measured per whole two-utterance segment, never charged twice for its two references. Fixed prefixes, fixed full-channel, one seeded random policy, raw-ASR-confidence order and raw-channel inverse-spectral-flatness selection are compared with exact multiple-choice integer-program oracles. Each budget uses at most one action per segment; a second exact solve minimizes cost among maximum-gain solutions. A fixed-action oracle schedule selects segments with GT while holding one processing action fixed, isolating trigger selection from action adaptation.')
 r.p('At 30 s additional warm-processing budget: best fixed prefix recovers 4/15 candidates, fixed-action oracle scheduling 9/15, dynamic oracle 10/15. The no-phrase-damage oracle also obtains 10/15. At 40 s the fixed-action oracle already matches 10/15. Thus most of this restricted gap is attributable to which segments are processed, not changing models. The random curve is one seed, not an expectation or uncertainty estimate. These exploratory development policy definitions were revised before any held-out test use; revision history is in configs/recovery_pilot_analysis.json.')
 r.fig('recovery_pilot_compute_damage')
 r.p('Action costs include preprocessing/separation and ASR; measured quality-feature overhead is charged to that policy. Shared baseline ASR takes 21.370 s and is reported separately. Candidate construction uses GT segments; realistic detection, cold starts, output I/O and scoring are excluded. These are restricted warm-processing curves, not end-to-end scheduler latency or FLOP comparisons. One independent parent session prevents a session-bootstrap confidence interval. Acoustic hallucination/artifact labels, calibrated confidence and full speaker-level C–E remain unavailable. 100 per-utterance/action records retain GT conditions, actual hypotheses, costs, nullable unmeasured fields and the exact proxy definition.')
 r.fig('arraydps_qualitative_case')
 r.h('5.1. Expanded recipe action analysis')
 r.p(f"The separate expanded pilot contains {recipe['action_records']} reference/action records. Among {recipe['candidates']} raw timed-phrase failures, the action union recovers {recipe['union_new']}, best fixed {recipe['best_fixed_new']}, unrestricted gap {recipe['unrestricted_oracle_gap']}. Oracle MVDR retains extra GT activity; its rows cannot establish a fair model ranking. Costs are charged once per segment, including shared audio read for each MVDR action, without double-counting its ASR.")
 r.fig('recipe_recovery_success_matrix');r.fig('recipe_recovery_compute_damage');r.fig('recipe_policy_comparison')
 r.p('Random scheduling now uses50prespecified seeds, keeping the same action/order within each seed across budgets. The displayed5th–95th percentile measures policy randomness on this fixed sample, not population uncertainty. Fixed full-channel, confidence, channel-quality and oracle comparisons use the same measured action costs; channel-quality overhead and shared baseline ASR are recorded. Real candidate detection, full latency and acoustic-artifact adjudication remain absent.')
 sc_component_evidence(r)
 adaptation_prior_evidence(r)
 sc_miss_attribution_evidence(r)
 full_cohort_evidence(r)
 five_sample_evidence(r)
 mmar_full_evidence(r)
 mmau_full_evidence(r)
 locata_contract_evidence(r)
 transfer_evidence(r)
 nsd_evidence(r)
 synthesis_evidence(r)
 completion_followup(r)
 supervised_extension(r)
 original_asr_followup(r)
 raise_workflow_followup(r)
 non_api_followup(r)
 existence_calibration_followup(r)
 measured_recovery(r)
 r.h('6. Validation and reproducibility')
 test=(ROOT/'results/logs/original_asset_followup_tests.log').read_text().strip().splitlines()[-1];r.p('Executed unit-test result: '+test+'. Tests cover interval scoring/matching, channel/sample preservation, nonzero phase signs, SCM symmetry, GCC delay, stable gated loss and gradients, literal KD, undefined reduction domains, known recovery-oracle optimum and RAISE routing fixtures. Official trained PhaseCoder forward and full ArrayDPS inference are separate integration evidence. An independent check also passed 32 synthetic fixture/configuration comparisons against dscore JER and NIST md-eval DER/MI/FA/CF, including nonzero collars and overlap exclusion. This limited parity check does not validate every benchmark condition. Original seven-paper training and original-task full held-out benchmarks remain unvalidated; the separate full-cohort identity diagnostic has been evaluated.')
 r.p('Commands are in docs/commands.md, with actual model invocations preserved per ArrayDPS case. Environment installation traces, failed attempts, checkpoint hashes and source commits are retained. PDF/SVG figures and 600 dpi PNGs have English captions and source CSV/NPZ data. All 60 catalogued reference figures and all 144 pages of nine source PDFs were visually reviewed via contact sheets; the ledger discloses that resolution. Native-resolution inspection of every embedded figure is not claimed.')
 r.h('7. Limitations and concrete completion requirements')
 r.p('Still required: original EEND training; exact trained MC/independent RTM configuration and original teacher/adaptation/KD training; complete PATSE training on the original supervision; completed task-matched SpatialNet training; verified PhaseCoder physical label/amplitude contract and benchmark protocol; full RAISE routing/extraction evaluation and original prompts (gated weight access is now authorized). Original paper scores remain unreproduced; measured-coordinate LOCATA has now run under explicitly qualified settings, and frozen cross-task PhaseCoder test predictions remain separate. These are substantive missing requirements, not a completed reproduction. Source searches, newly located training data and exact remaining assets are documented in docs/asset_search.md and each baseline specification.')
 r.finish()
 r=Report('research_observation_report','Research Observation Report: Evidence, Hypotheses and Limits')
 if Path('results/logs/hour_scale_training_policy.json').exists():
  r.p('Training-time audit, 22 November 2026. The published PhaseCoder encoder took 14 days plus 17 hours on eight TPU v5p accelerators. This study loads its released weights. The SpatialNet authors did not report a LibriCSS stopping epoch or total training time. The 100-epoch SMS-WSJ-Plus example cannot establish their LibriCSS compute budget. Both local million-update plans and the full synthetic-corpus expansion have been removed from automatic execution. The paired local MCA training comparison has a one-hour wall-clock ceiling; original held-out inference and scoring continue.')
 r.p('**Full original-paper reproductions verified: 0 of 7.** The experiments below measure three different outcomes: speaker activity on a timeline, exact recognition of a supplied utterance, and source-signal quality. Each comparison retains its own reference and denominator.')
 r.h('1. Experimental setup / dataset characteristics')
 r.p('The four local corpus adapters supplied 90,922 scored utterance records. Experiments use 54 held-out LibriCSS recordings, 129 NOTSOFAR test meetings, mono MCoRec participant rosters and 14 synchronized WOLF array recordings. Additional public corpora provide physical source directions, reference audio and original-domain evaluations. The speaker-directed replay study uses 65 calibration-speaker-disjoint dialogues with four physical placements each. Source groups and unavailable annotations are preserved in each ledger.')
 r.fig('dataset_characteristics')
 r.p('Source-disjointness qualification for all LibriCSS results: the official session split shares430 source-utterance IDs and31 speakers between dev and test;946 test utterances reuse dev source IDs. Parent-session bootstrap intervals condition on this released corpus, not independent underlying speech or unseen-source generalization. Exact audit: results/metrics/libricss_source_reuse.json. No frozen settings or predictions were changed.')

 r.h('2. Baseline reproduction results');r.table(['Baseline','Current evidence','Missing reproduction work'],base,[82,185,226]);r.p('Full per-paper equation maps are in docs/specs. ArrayDPS numerical inference and PhaseCoder pretrained inference and the nominal-geometry probe are executable. The original NSD/spatial-module tests are qualified component evidence. Full EEND-TA now also has supplementary local training and held-out evaluation, detailed in the follow-up; original large-scale pretrained reproduction remains incomplete. RAISE DIRECT now covers all 1,000 MMAR and 1,000 public MMAU test-mini questions; full-agent inference remains incomplete; executed component paths and authentication status are reported in the follow-up section. Superseded ArrayDPS configuration results are archived, not silently deleted or selectively reported.')
 r.h('3. Failure characterization');r.p('The cited estimated SC initializer is now evaluated on all 60 LibriCSS recordings, and all 60 recordings also have estimated-prior spatial refinement. Observations 13 and 14 report actual speaker and utterance misses, automatic counts, activity recovery and false-alarm risk with their scope limits. These results are distinct from the earlier oracle-conditioned NSD diagnostic. Full trained target-system evaluation remains incomplete; findings for this initializer cannot be assigned to all seven baselines.')
 r.h('4. Spatial feature effectiveness');r.fig('spatial_feature_diagnostic');r.fig('overlap_identity_diagnostic')
 r.fig('phasecoder_nominal_geometry_probe');r.p('The learned-feature comparison uses 539 common NOTSOFAR probes and exactly matched 250 ms snippet input extent. Its feature values differ from the earlier probe because that earlier one retained fractional final snippets. Nominal official geometry is explicitly provisional; location labels remain absent.')
 r.p('The protocol was subsequently frozen and expanded to all eligible36development/129testmeetings. '+phase_test_evidence+' Enrollment coverage is65.50% on dev and74.78% on test; scores cannot be attributed solely to spatial features. No source-location labels are available.');r.fig('phasecoder_full_split_comparison');r.fig('phasecoder_full_overlap');r.fig('phasecoder_full_complementarity')
 r.h('5. Model complementarity / recovery oracle');r.fig('feature_success_heatmap');r.p('This first matrix concerns feature descriptors, not separation models. A separate 20-utterance matrix now compares actual ArrayDPS and oracle cACGMM–MVDR2/4 / 7-channel actions. It uses a timed exact-phrase transcription proxy on oracle segments; GT activity additionally conditions MVDR. Its unrestricted union recovers 10 new phrases, exactly the best fixed 4-channel count. This does not establish seven-model speaker recovery.');r.fig('recovery_pilot_success_matrix');r.fig('recovery_pilot_complementarity')
 r.h('6. Compute–recovery trade-off');r.fig('channel_subset_diagnostic');r.fig('arraydps_compute_pilot');r.p('The feature probe shows only small aggregate channel-subset headroom. Separately, 40 measured recovery actions allow a restricted warm-processing budget analysis. At 30 s, best fixed prefix/fixed-action oracle scheduling/dynamic oracle recover 4/9/10 new timed phrases. A single fixed action with oracle trigger selection captures most of the gap; unlimited action choice adds zero recoveries. Real candidate detection is missing, so no end-to-end scheduler claim follows.');r.fig('recovery_pilot_compute_damage')
 r.h('7. False recovery / damage risk');r.fig('arraydps_asr_paired');r.p(f"Corrected ArrayDPS cpWER worsens in {array['cp_worsened_cases']}/10 cases and improves in {array['cp_improved_cases']}/10 under the stated pilot. This is a measured downstream transcription result, not a definitive mechanism diagnosis. Acoustic hallucination, duplication and word damage need alignment/listening or validated annotation. Consistency of summed outputs with the mixture is insufficient to certify correct separation.")
 r.p('The follow-up sensitivity experiment retains the original outputs and adds two explicitly qualified recipe conditions on the same fixed development cohort. '+recipe_evidence+'. None of the conditions uses GT result-based sampling retries.');r.fig('arraydps_recipe_sensitivity')
 r.p(f"Expanded action matrix: {recipe['action_records']} records, union new {recipe['union_new']}, best fixed new {recipe['best_fixed_new']}, unrestricted gap {recipe['unrestricted_oracle_gap']}. Fifty frozen random-policy seeds describe algorithmic variability, without inventing independent-session confidence intervals.");r.fig('recipe_recovery_success_matrix');r.fig('recipe_recovery_compute_damage');r.fig('recipe_policy_comparison')
 r.p('The separate follow-up changes only the guidance normalization expression while retaining the released shared clipping attenuation and all other sampler rules. '+guidance_evidence+'. The hypothesis was chosen after development outcomes; no held-out validation or complete paper reproduction is implied.');r.fig('arraydps_guidance_ablation')
 r.flow.append(PageBreak()); r.h('8. Key observations within the executed scope')
 def obs(title,rq,setup,evidence,figure,interpretation,insufficiency,implication,limitations):
  first_flow = len(r.flow)
  r.h(title,2)
  for k,v in [('Research Question',rq),('Experimental Setup',setup),('Quantitative Evidence',evidence),('Supporting Figure / Table',figure),('Interpretation',interpretation),('Why Existing Methods Are Insufficient',insufficiency),('Implication for New System Design',implication),('Limitations / Alternative Explanations',limitations)]:r.p('**'+k+':** '+v)
  block = r.flow[first_flow:]
  r.flow[first_flow:] = [KeepTogether(block)]
 obs('Observation 1 — Spatial identity cues remain useful but degrade under overlap (diagnostic)',
 'Does a fixed simple spatial descriptor retain target identity as overlap grows?',
 'Same temporal oracle enrollment and cosine-prototype classifier; fixed full-array features; second-half probes; whole-utterance overlap bins.',
 'NOTSOFAR IPD accuracy is 53.99% versus magnitude 32.65% (539 probes); IPD error is 23.60% for zero overlap (n=89) and 56.30% above .5 overlap (n=357). LibriCSS IPD error is 5.22% at zero overlap (n=134) and 46.67% above .5 (n=90).',
 'spatial_feature_diagnostic; overlap_identity_diagnostic; matching CSVs.',
 'Spatial descriptors contain identity-related information in these sessions, but a single pooled descriptor does not resolve all overlapping sources.',
 'The tested descriptor/prototype method is limited; no conclusion about the insufficiency of trained PhaseCoder, SpatialNet or the seven complete systems follows.',
 'Hypothesis: evaluate overlap-conditioned spatial confidence and multi-source representations after obtaining trained baseline outputs.',
 'Oracle labels, within-session enrollment, heterogeneous annotation units, unknown-speaker errors, first-two-second audio versus whole-utterance overlap, possible motion/voice-quality confounds, only one independent LibriCSS cluster. The relation is not causal.')
 obs('Observation 2 — Feature-oracle gains depend strongly on the corpus (diagnostic)',
 'Are the errors of simple features complementary enough to motivate selection experiments?',
 'Same four descriptor predictions on every probe; oracle is correct if any descriptor is correct, using evaluation labels only.',
 'NOTSOFAR: best fixed IPD 291/539 (53.99%); any-feature oracle 352/539 (65.31%), gap 61 utterances/11.32 percentage points. LibriCSS: best fixed ILD 210/264 (79.55%); oracle 214/264 (81.06%), gap 4/1.52 points.',
 'feature_success_heatmap and feature_success_matrix_{dataset}.csv.',
 'The probe exposes complementary errors on NOTSOFAR, while aggregate headroom is small on LibriCSS. Both outcomes must be retained.',
 'A fixed descriptor leaves measurable headroom in one diagnostic; this does not show that the best trained model leaves recoverable speech.',
 'Hypothesis: test whether inference-time cues predict complementary recovery outcomes; stop pursuing complex scheduling if held-out model-action oracle gaps are similarly small.',
 'Oracle uses GT and has no compute constraint; descriptors differ in dimension/pooling, no causal attribution to spatial geometry, no deployment policy, no multi-model recovery evidence.')
 gains=[]
 for ds,g in subset.groupby('dataset'):
  best=g[g.channels==4].correct.max();full=g[g.channels==7].correct.iloc[0];gains.append(f'{ds}: best four {pct(best)}, full seven {pct(full)}, difference {100*(best-full):.2f} points')
 obs('Observation 3 — This probe shows little aggregate gain from selecting four channels',
 'Does using all available channels substantially hurt the tested representation?',
 'All six channel 0 pairs, twenty channel 0 four-channel subsets and full seven channels; identical classifier/probes.',
 '; '.join(gains)+'.',
 'channel_subset_diagnostic.csv and figure.',
 'There is no large aggregate advantage for post-hoc best-four selection in this probe, despite variability among pairs.',
 'No evidence here establishes a material full-channel deficiency in trained systems. A negative or small result constrains, rather than supports, a novelty claim.',
 'Prefer a simple fixed/full-channel policy unless matched held-out recovery gains and actual cost savings justify dynamic selection.',
 'Best subset is chosen retrospectively from twenty candidates; no adjusted selection uncertainty, no learned-model retraining, uncalibrated nominal geometry for NOTSOFAR, no FLOP-based fairness.')
 agg={x['action']:x for x in array['aggregate']}
 obs('Observation 4 — Added separation does not guarantee downstream ASR improvement (restricted pilot)',
 'What happens when the actual released ArrayDPS sampler is added before the same ASR backend?',
 'Ten fixed two-utterance development overlap segments; same three microphones; oracle segmentation/count 2; one trial; exact effective released-code recipe, 400 steps.',
 f"Raw cpWER {pct(agg['raw_channel_0']['cpWER'])}, ArrayDPS cpWER {pct(agg['arraydps_3ch']['cpWER'])}; raw ORC-WER {pct(agg['raw_channel_0']['orcWER'])}, ArrayDPS ORC-WER {pct(agg['arraydps_3ch']['orcWER'])}. cpWER improves/worsens/ties on {array['cp_improved_cases']}/{array['cp_worsened_cases']}/{array['cp_tied_cases']} cases. Warm ArrayDPS+ASR processing RTF {agg['arraydps_3ch']['measured_processing_RTF']:.2f}.",
 'arraydps_asr_paired, arraydps_compute_pilot, arraydps_paired.csv, all raw hypotheses/waveforms.',
 'Additional compute is not sufficient evidence for useful recovery in this tested setup. The measured result must be reported even if unfavorable.',
 'This only characterizes this checkpoint, released-code recipe, ASR backend and short local cohort. It does not invalidate the original paper or prove all existing separation methods fail.',
 'Hypothesis: a verification stage should compare original and processed evidence and preserve a bypass option; establish its benefit on a larger matched candidate/action cohort before system design.',
 'One independent parent session, only ten short segments, single seed/trial, original-paper/code parameter discrepancies, out-of-domain low-level recordings, no aligned source-quality metric, raw cpWER has a single-stream constraint, artifacts not adjudicated.')
 obs('Observation 5 — No unrestricted action-complementarity gain in this lexical pilot',
 'Do other actions recover reference phrases missed by the strongest fixed action?',
 'Twenty references in ten development oracle overlap segments; raw/ArrayDPS and GT-initialized cACGMM–MVDR2/4 / 7-channels; exact normalized phrase and 0.5 s endpoint tolerance.',
 'Raw correct 5/20. Among 15 baseline failures, new recoveries are 0/5/10/9 for ArrayDPS/2ch/4ch/7ch. Union 10, best fixed 10, oracle gap 0; one phrase unique to 4 ch.',
 'recovery_pilot_success_matrix, recovery_pilot_complementarity; pilot_timed_phrase_records.jsonl.',
 'For these candidates, adding the other actions to 4 channel MVDR does not enlarge the recovered set. Lower 7-channel cpWER and lower 4-channel timed-phrase failure reflect different metrics, not contradictory arithmetic.',
 'No broad existing-method insufficiency is established. The result argues against claiming model diversity alone as a motivation on this cohort.',
 'Require a replicated held-out nonzero oracle gap before designing a complex per-utterance model selector.',
 'One parent session; MVDR receives extra GT activity; no speaker tracking; exact phrase proxy can fail for timing alone; not a fair ranking of seven trained systems.')
 obs('Observation 6 — Oracle trigger selection accounts for most of the limited-budget gap',
 'Does dynamic action selection add value beyond selecting when to use one fixed action?',
 'One action per segment; measured warm separation+ASR costs; fixed ordered prefixes and exact two-stage MILP oracles; no GT used in confidence/channel-quality features.',
 'At 30 s, best fixed prefix 4/15, fixed-action oracle schedule 9/15, dynamic oracle 10/15; zero-phrase-damage oracle 10/15. At 40 s fixed-action scheduling also reaches 10/15. Unlimited action-choice gap 0.',
 'recovery_pilot_compute_damage; pilot_budget_results.jsonl and pilot_segment_actions.jsonl.',
 'The large prefix-versus-oracle gap mostly reflects which segments are revisited; changing actions contributes only one extra phrase at the 30 s sampled budget.',
 'A fixed chronological policy wastes part of this restricted budget. This is not evidence that an implementable dynamic scheduler can reproduce the oracle, or that model switching is necessary.',
 'First test a cheap reliable trigger with a strong fixed action; justify action selection only after its separate benefit exceeds feature/detector overhead.',
 'GT candidates and activity; baseline ASR 21.370 s shared; detector/cold-start costs missing; no FLOPs; random-policy seed variability is not population uncertainty; exploration on dev only; no latency SLA or external validity.')
 obs('Observation 7 — Unconditional reprocessing can lose previously correct timed phrases',
 'Does satisfying more reference phrases preserve existing correct phrases?',
 'Paired raw-versus-processed outputs on the same 20 references; no truth-based repair of ASR transcripts.',
 'ArrayDPS newly recovers 0 and loses 5 previously correct phrases. MVDR 2/4/7 ch recovers 5/10/9 and each loses 1. A GT-selected no-damage segment oracle retains all 10 possible new recoveries within 30 s.',
 'recovery_pilot_compute_damage and the per-utterance success matrix.',
 'The proxy exposes a measurable preservation risk and an oracle bypass opportunity; low aggregate WER alone does not certify preservation of every already-correct utterance.',
 'These unconditional actions do not guarantee lexical preservation. There is no validated acoustic hallucination label or evidence that a practical verifier can identify harmful cases.',
 'Evaluate a bypass/verifier against both new correctness and damage; preserve original evidence. This remains a design hypothesis until held-out trigger/verifier tests exist.',
 'Exact phrase/timing proxy, one development parent, differing oracle information; loss of a criterion is not proof of generated nonexistent speech or speaker-ID error.')
 obs('Observation 8 — Initial six-meeting development probe: limited learned-feature benefit',
 'Does the original pretrained PhaseCoder representation improve this particular oracle-enrolled speaker-identity diagnostic?',
 'Six NOTSOFAR dev sessions, 539 second-half probes, first-half solo enrollment; identical 7-channel samples in complete 250 ms snippets; official nominal geometry with unresolved TODO; unchanged PhaseCoder checkpoint, mean pooling and cosine classification.',
 'PhaseCoder 284/539 (52.69%), IPD 307/539 (56.96%). Paired session-bootstrap difference -4.27 points, 95% interval [-6.55, -1.94] with 6 clusters. Phase-only successes 21, IPD-only 44; two-feature oracle union 328/539 (60.85%).',
 'phasecoder_nominal_geometry_probe; phasecoder_probe/summary.json, probabilities/embeddings and exact sample-index records.',
 'A learned localization representation is not automatically the strongest identity descriptor under this pooling/classifier and geometry assumption. Some instance-level complementarity exists despite its lower aggregate accuracy.',
 'This is not proof of a deficiency in the original localization task. It does show that adding this representation without validating the downstream use is insufficient evidence of improvement.',
 'Treat representation choice and pooling as hypotheses to validate; measure the held-out value of complementary features before adding their cost to a selector.',
 'Only 6 development clusters; source geometry TODO; oracle enrollment; no speaker-location GT; location-to-speaker identity is not one-to-one; pooling is a supplemental design choice; no trained classifier/ablation and no original localization score.')
 obs('Observation 9 — The initial aggregate gap is not established on the larger test cohort',
 'Does the original six-meeting comparison extend to new meetings under unchanged settings?',
 'Frozen original classifier/features; every eligible36dev and129testmeeting,4,638/12,778probes; one7-channel device each. GT first-half solo enrollment remains explicit. 2,000 meeting-cluster bootstrap replicates.',
 phase_test_evidence,
 'phasecoder_full_split_comparison; phasecoder_full_complementarity; phasecoder_full_probe/summary.json and all per-meeting records.',
 'The test interval includes zero; neither a directional difference nor equivalence is established. Instance-level complementary outcomes remain despite the small aggregate difference.',
 'No insufficiency of either original model is proved. A six-meeting development comparison alone is inadequate evidence for a general feature ranking.',
 'Validate downstream pooling/classification on new meetings; a descriptor oracle can motivate a selective-feature hypothesis, but cannot establish recovered speech, a practical selector or its cost benefit.',
 'Oracle enrollment, provisional geometry, no DOA labels, supplemental classifier. The union uses GT. Test outputs have now been analyzed and cannot serve as untouched data for future tuning.')
 obs('Observation 10 — Enrollment coverage materially limits the closed-set diagnostic',
 'How much of the all-probe error reflects unavailable target identities rather than the tested descriptor?',
 'Post-hoc descriptive stratification of the same saved predictions; no new inference, thresholds or cohort substitution. An identity is enrolled only if first-half eligible solo speech exists.',
 f"Dev enrolled {en['dev','IPD']['n']}/4638 (65.50%); test {en['test','IPD']['n']}/12778 (74.78%). All3,223 unenrolled test probes fail by construction. On the9,555 enrolled test probes, PhaseCoder {pct(en['test','PhaseCoder']['mean'])}, IPD {pct(en['test','IPD']['mean'])}; primary all-probe values are52.52% and53.21%.",
 'phasecoder_full_overlap; phasecoder_full_enrolled_only.csv; enrollment flags in every prediction row.',
 'Primary accuracy conflates enrollment availability with representation/classifier error. The large conditional shift is a change of denominator, not an improvement to a model.',
 'This closed-set diagnostic has no mechanism to create a missing identity. That limitation cannot be attributed to the seven original systems or called observed missed-speaker recovery.',
 'Separate candidate discovery, enrollment availability and conditional attribution when designing Experiment A; evaluate new-speaker insertion with a discovery-capable trained baseline.',
 'Post-hoc descriptive analysis; target enrollment correlates with activity/overlap, so conditioning is not a causal control. Original-task localization and blind speaker counting remain unevaluated.')
 obs('Observation 11 — Downstream results must be tied to the executed reconstruction profile',
 'How sensitive is the original local ArrayDPS conclusion to paper-versus-code reconstruction choices?',
 'Same ten frozen LibriCSS development segments,20references, original EMA prior,400steps, one trial/seed2026 and matched CPU ASR. Separate released-code, four-parameter and qualified C.2 profiles; ambiguous paper branches documented before the new inference.',
 recipe_evidence+f". Expanded action union/best fixed {recipe['union_new']}/{recipe['best_fixed_new']}; unrestricted gap {recipe['unrestricted_oracle_gap']}.",
 'arraydps_recipe_sensitivity; recipe_recovery_success_matrix; arraydps_recipe_comparison/summary.json; full waveforms/ASR logs.',
 'The measurements bound conclusions to explicit execution profiles. Qualified C.2 slightly improves raw cpWER but worsens raw ORC-WER and newly satisfies no complete timed phrase. This paired sensitivity analysis does not reproduce SMS-WSJ results or establish which individual setting caused a difference.',
 'A model name alone is insufficient experimental specification when the paper and released driver disagree. No broad claim that all separation methods fail follows.',
 'Carry configuration provenance into every recovery action; test bypass and damage controls on a larger task-matched held-out candidate set before motivating a scheduler.',
 'One parent session, oracle boundaries/count, single sampling trial, simultaneous setting changes including removal of gradient clipping, unresolved printed ambiguities, retained FCP stabilizers, unequal GT conditioning for MVDR, and lexical proxy rather than adjudicated acoustic fidelity.')
 obs('Observation 12 — Independent normalization alone does not reproduce the C.2 gain',
 'Does changing only the normalization expression explain the entire three-recipe difference?',
 'Post-result follow-up on the same ten frozen development segments. Four-parameter released sampler control versus independent array/reference normalization. Shared clipping attenuation, epsilon, SNR and step gates, IVA scaling, filter branch and Heun indices retained. One seed/trial and matched ASR.',
 guidance_evidence+'. All20references and228words remain; no independent-session confidence interval is estimable.',
 'arraydps_guidance_ablation; arraydps_guidance_comparison/summary.json; guidance_timed_phrase_records.jsonl.',
 'Independent normalization alone increases pooled cpWER by9.21percentage points, with2improved/7worsened/1tied segments and no new complete timed phrase. It therefore does not reproduce the C.2 benefit under the retained sampler settings. This does not establish that shared normalization is universally better: other changes and their interactions remain unresolved.',
 'An uncontrolled multi-change comparison cannot identify a failure mechanism. This control improves attribution but remains insufficient for claims about all speakers, rooms, samplers or full-system recovery.',
 'Track numerical guidance rules as part of action provenance and validate their downstream effect with matched inputs; preserve a bypass option and separate word error from complete utterance recovery.',
 'Development hypothesis chosen after earlier outcomes, one parent session, one seed, oracle segmentation/count, trajectory-dependent gradients, no aligned source score or acoustic-artifact labels. Further independent data are required before claiming a general mechanism.')
 sc_component_evidence(r,research=True)
 adaptation_prior_evidence(r,research=True)
 sc_miss_attribution_evidence(r)
 full_cohort_evidence(r)
 five_sample_evidence(r,research=True)
 mmar_full_evidence(r)
 mmau_full_evidence(r)
 locata_contract_evidence(r)
 transfer_evidence(r)
 nsd_evidence(r)
 synthesis_evidence(r)
 completion_followup(r)
 supervised_extension(r)
 original_asr_followup(r)
 raise_workflow_followup(r)
 non_api_followup(r)
 existence_calibration_followup(r)
 measured_recovery(r)
 from scripts.report_measured_recovery import observation_cards
 observation_cards(obs)
 r.flow.append(PageBreak()); r.h('9. Research implications / potential novelty')
 r.p('Background: multi-speaker processing combines source discovery, attribution, separation and lexical recognition; their failures and required inputs differ. Executed observations: the simple spatial probe degrades under overlap, feature complementarity is corpus-dependent, aggregate channel-subset headroom is small, and separation can change ASR adversely. The restricted action pilot has zero unlimited complementarity gain, mostly trigger-selection headroom at limited cost, and measurable timed-phrase damage. Motivation is therefore conditional: test whether actual missed utterances are recoverable by complementary actions and whether safe selective processing improves matched cost budgets. No final system novelty is established yet.')
 r.p('The additional attribution separates missing identity from absent activity: all nine completely missed SC speaker instances retain some solo speech, covering 79.03% of their combined solo duration. Five ArrayDPS samples expose a second distinction: mixture-reconstruction selection and lexical correctness disagree on four of ten segments. Finally, the unchanged QA author scorer can accept order-reversed options, so faithful use of a released scorer still needs an independent structural check. These scoped results motivate separate discovery, identity and lexical verification hypotheses; none alone establishes a new system or a causal mechanism.')
 r.p('The full qualified NSD follow-up adds a negative result: none of 301 initial test misses crosses the fixed 50% recovery threshold, 8 previously covered utterances are damaged, and DER rises 18.63% to 26.23%. Adding this action leaves the four-action unlimited union gap at zero. Conversely, the exploratory PhaseCoder contract yields 65 additional direction successes in a four-profile GT union, while the four-channel profile loses 73 directions previously correct with eight channels. These are different tasks. Neither result proves recoverable words or a deployable scheduling benefit; they support testing input-contract validity, action complementarity and damage together.')
 local_comparison=Path('results/metrics/beyond_der_local/analysis_triple/summary.json')
 if local_comparison.exists():
  local=json.loads(local_comparison.read_text())
  evidence='; '.join(f"{row['dataset']}: union {row['oracle_activity_recovered']:,}, best fixed {row['observed_best_fixed_recovered']:,}, additional {row['oracle_gap']:,}" for row in local['activity_complementarity'])
  r.p('The completed local EEND-TA comparison provides a separate, positive activity-complementarity result across the two hybrid objectives: '+evidence+'. Thus the earlier spatial-action pilot\'s zero gap does not generalize to every action pool. However, each diarizer uses its own GT session mapping for analysis; alpha=2 includes extra training, original pretraining is missing, and the actions also damage previously covered activity. No lexical recovery or matched-budget scheduling benefit is established. The accompanying DER/counting disagreement and uncalibrated existence probabilities motivate validating both the recovery trigger and recovered identity, rather than choosing either from DER alone.')
 r.p('The five-action LibriCSS activity oracle illustrates the importance of identity. Independent reference matching gives 159 recoveries versus 150 for the best fixed action. Reconciliation through predicted identities gives 150 in both cases. A candidate scheduler therefore needs evidence that it can assign recovered words to the correct speaker. On the independent 54-utterance confidence experiment, 12 of 13 stream changes increased word errors, and two selected transcripts were empty. An independent raw-speech preservation check is a testable design hypothesis. The limited separator training constrains both the attainable word recovery and the observed damage.')
 r.p('A future design hypothesis is a candidate detector plus confidence/spatial-quality action selector and an evidence-consistency verifier. This is not an implemented Ours. Necessary evidence includes session-level low-activity misses, held-out per-action recovery success, a material dynamic-versus-best-fixed oracle gap after charging detector/feature/ASR costs, and a favorable correct-versus-damaged recovery frontier. If those gaps are small or harm dominates, a fixed policy with bypass may be the justified outcome.')
 r.p('Nearby work already studies low-activity speaker losses, slot limits, selective reruns and extra-speaker damage: Yamaguchi, arXiv:2611.19160v1 (14November2026). These themes alone are not novel. Spatially informed action choice would require independent matched cost/damage evidence beyond trigger selection; the present pilots do not establish that contribution. Source: https://arxiv.org/abs/2611.19160; detailed comparison in docs/asset_search.md.')
 r.h('10. Limitations / future experiments')
 r.p('Finish the highest-priority trained baseline before ranking methods. EEND architecture/trainer and original NSD/WPE/cACGMM components now execute, but original training and full MCA integration remain. Resolve unconfirmed details, acquire/train task-matched weights and run A immediately. Obtain PATSE details/DOA and resolve the measured-coordinate PhaseCoder label/amplitude ambiguities before treating angle-based B/C as original-paper evidence. ArrayDPS now covers all 15 LOCATA static multisource recordings with supplied source counts. The original WSJ-derived test set and a count estimator that works without that oracle remain outstanding. Original RAISE generation/extraction components now execute with authorized weights; paid GPT routing and dependent full-agent evaluation are deferred at the user\'s request; all 1,000 MMAR and 1,000 public MMAU test-mini DIRECT questions have run under a fixed reconstructed prompt and disclosed 30 s frontend. No full A–E conclusion or seven-baseline reproduction claim is warranted by the current artifact.')
 r.finish();print('Wrote evaluation and research reports (PDF + Markdown)')
if __name__=='__main__':main()
