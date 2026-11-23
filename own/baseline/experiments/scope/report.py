"""Build the feasibility report and research figure only from measured, frozen results."""
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scripts.reports import Report
from scripts.independent_audit_report import page,link
from .common import *
from .policy import MODES

E=ROOT/'evaluation'
import scripts.reports as reports
if ROOT.resolve()!=Path('results/scope').resolve():
    reports.ROOT=ROOT/'publication'
FIG=reports.ROOT/'results/figures/scope_gain_damage_compute'
NAMES={'unchanged':'First pass','always':'Fixed arm','always_channel':'Fixed mic selection','always_spatialnet':'Fixed SpatialNet','confidence':'Confidence',
       'physical':'Acoustic + spatial','llm_guided':'LLM-guided','full_no_llm':'SCOPE without LLM','full_no_spatial':'SCOPE without spatial verifier',
       'verify_only':'Verification only','full':'Full SCOPE','oracle_recheck':'Recheck oracle','oracle_joint':'Joint oracle'}
MOD={'ac':'Acoustic','sp':'Spatial','as':'Acoustic + spatial','llm':'LLM, past context','llm_current':'LLM, current only',
     'ac_llm':'Acoustic + LLM','sp_llm':'Spatial + LLM','as_llm':'Acoustic + spatial + LLM'}

def fmt(v,scale=1,dec=2):
    return '—' if v is None else f'{v*scale:.{dec}f}'
def pct(v):return fmt(v,100,1)
def write_csv(name,rows):
    with (E/name).open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator='\n');w.writeheader();w.writerows(rows)

def figure(C,budgets,primary):
    FIG.parent.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'pdf.fonttype':42,'svg.fonttype':'none','svg.hashsalt':'scope-notsofar-20261123','axes.spines.top':False,'axes.spines.right':False})
    fig,(ax,bx)=plt.subplots(1,2,figsize=(8.1,3.35),gridspec_kw={'width_ratios':[1,1.3]},layout='constrained')
    shown=['always','confidence','physical','llm_guided','full_no_llm','full']
    active=C[str(primary)]
    ys=np.arange(len(shown));ax.barh(ys,[-active[p]['damage_s'] for p in shown],color='#b65e38',label='Damaged')
    ax.barh(ys,[active[p]['recovered_s'] for p in shown],color='#347568',label='Recovered')
    ax.axvline(0,color='#323232',lw=.7);ax.set_yticks(ys,[NAMES[k] for k in shown]);ax.invert_yaxis()
    ax.set_xlabel('Attributed reference speech (speaker-s)');ax.legend(fontsize=7,loc='lower center',bbox_to_anchor=(.5,-.40),ncol=2,frameon=False)
    ax.set_title('(a) Recovery and damage',loc='left',fontweight='bold')
    colors=['#a25e33','#228073','#7360a0','#1c4f7f','#444444']
    for p,c,marker in zip(['always','physical','full_no_llm','full','oracle_joint'],colors,['s','^','v','o','D']):
        x=[C[str(b)][p]['extra_s']/6 for b in budgets];y=[C[str(b)][p]['gain_s'] for b in budgets]
        bx.plot(x,y,color=c,marker=marker,ms=4,lw=1.25,ls='--' if p.startswith('oracle') else '-',label=NAMES[p])
    bx.axhline(0,lw=.7,color='#777777');bx.set_xlabel('Mean extra processing per meeting (s)');bx.set_ylabel('Net speaker error saved (speaker-s)')
    bx.set_title('(b) Measured compute and net gain',loc='left',fontweight='bold')
    bx.legend(loc='lower center',bbox_to_anchor=(.5,-.44),ncol=3,fontsize=6,frameon=False)
    for a in [ax,bx]:a.grid(axis='x' if a is ax else 'y',color='#e2e5e5',lw=.55);a.set_axisbelow(True)
    for ext,metadata in [('pdf', {'CreationDate':None,'ModDate':None}),('svg',{'Date':None}),('png',{})]:
        fig.savefig(FIG.with_suffix('.'+ext),dpi=360 if ext=='png' else None,bbox_inches='tight',metadata=metadata)
    svg=FIG.with_suffix('.svg')
    svg.write_text('\n'.join(line.rstrip() for line in svg.read_text().splitlines())+'\n')
    plt.close(fig)
    FIG.with_suffix('.caption.txt').write_text(f'Paired NOTSOFAR replay on six previously exposed meetings, ten decisions each. (a) Correct reference-speaker activity recovered and previously correct activity lost at the common {primary:.2f} s extra-compute cap per meeting. Damage is plotted to the left of zero. (b) Each marker is a dev-registered budget. Net gain is the reduction in miss, false-alarm and confusion speaker-time under the unchanged first-pass scoring map. The joint oracle sees the reference and measured action costs. Lines connect budget runs; they do not establish a Pareto frontier.\n')

def main():
    f=read(ROOT/'frozen_policy.json');A=read(E/'A.json');B=read(E/'B.json');C=read(E/'C.json');J=read(E/'judgment.json')
    budget=J['primary_budget'];p=C[str(budget)];u=C['1000000.0'];n=J['label_counts']
    write_csv('compute.csv',[dict(budget=b,policy=k,**v) for b,ps in C.items() for k,v in ps.items()])
    write_csv('detection.csv',[dict(mode=k,**{i:v for i,v in x.items() if i!='actions'}) for k,x in A.items()])
    write_csv('verification.csv',[dict(proposer_and_gate=k,target=t,**mat) for k,z in J['structural_and_missing'].items() for t,mat in z.items()])
    figure(C,f['extra_budgets'],budget)
    r=Report('scope_feasibility','SCOPE feasibility study',stable_output=True)
    r.p('Physically Verified Online Speaker Correction with Contextual Reasoning and Active Spatial Processing')
    r.h(J['overall'],2)
    r.p('All 13 prespecified NOTSOFAR recordings were processed under a block-end deadline. Seven official development meetings supplied four fit and three calibration groups. Six session-disjoint test meetings had been exposed in previous baseline work. This is an exploratory held-fixed evaluation, with no new independent corpus claim.')
    r.table(['Question','Predeclared endpoint','Result'],[[f'Q{i+1}',v,'Met' if passed else 'Not established'] for i,(v,passed) in enumerate(zip(
        ['Incremental detection at matched 10% false alarm','Fewer false accepts with retained useful speaker edits','Positive net gain beyond the fixed arm at equal budget','Increment beyond three matched ablations'],J['endpoint_pass']))],[65,300,128])
    r.p(f'First pass on the six meetings: DER {pct(p["unchanged"]["DER"])}%, speaker macro recall {pct(p["unchanged"]["speaker_macro_recall"])}%, chronological WER {pct(p["unchanged"]["WER"])}% on {p["unchanged"]["words"]} reference words. At the primary cap, full SCOPE spent {p["full"]["extra_s"]:.2f} extra seconds in total, made {p["full"]["calls"]} spatial checks and saved {p["full"]["gain_s"]:+.2f} speaker-seconds. Positive net means lower miss + false alarm + confusion under a common identity map.')
    r.p('The six audited baseline checkpoints are frozen at 41b77abb9. Beyond DER is a limited reproduction. The reference diarizer here is released Community-1 with unknown speaker count. The design does not benefit from artificial errors injected into a weak baseline.')
    page(r,'Cohort, causality and minimal architecture')
    r.p('One hash-selected meeting group and one physical seven-channel device per manifest entry. Fixed excerpt from 40 to 160 s. First 20 s establish enrollment and conversational history; next 100 s are scored. The same ten consecutive decisions per meeting include easy, uncertain and erroneous blocks. Selection used no labels or ASR outcomes. Source speakers can recur across meeting IDs.')
    r.p('Raw channel 0 → unknown-count Community-1 on the available prefix and local Whisper large-v3-turbo on the current 10 s → latest eligible estimated turn and up to eight prior transcribed turns → constrained Qwen2.5-3B-Instruct action → acoustic/spatial verifier → optional physical recheck → emit the block once. Past first-pass IDs are immutable. Corrected outputs do not recursively update future enrollment in this pilot. The deadline model admits the completed block, never later blocks. It is not a word-instantaneous streaming latency claim.')
    r.p('KEEP preserves output. RELABEL changes one anchor. SPLIT moves its suffix at an ASR word boundary. MERGE joins a nearby differently attributed predecessor. SUSPECT_MISSING requests evidence; its acceptance alone inserts zero speech and zero words. No ASR text is generated by the LLM. Closed-choice letters are rotated deterministically per block; probabilities are normalized across offered tokens. The current-only control runs the same model and menu without transcript history.')
    r.p('Acoustic input includes the released WeSpeaker embedding, cosine similarity to earlier low-overlap estimated speaker exemplars, ASR confidence, activity duration and overlap. Spatial input includes bandwise signed IPD, normalized complex SCM, coherence, grid-steered direction agreement and the released PhaseCoder embedding. Direction and PhaseCoder use the organizer’s nominal array order and geometry. No physical ground-truth DOA is assumed.')
    r.p('Two recheck arms were executed on each scored block and shared by all policy replays: select one noncentral mic by within-block energy contrast; or run the frozen 10k SpatialNet and select its strongest output by energy. Re-run the identical diarizer on past raw audio plus this waveform and re-run Whisper on the waveform. This whole-block operation can suppress a quiet speaker. The pilot does not test oracle DOA, arbitrary subsets, new-speaker enrollment or every separation model.')
    page(r,'A | Can conversational context locate speaker errors?')
    r.p(f'Development fit had 40/40 positive blocks under the original broad criterion of 0.30 s of miss or confusion. Before test scoring we registered severe error as miss + confusion ≥40% of reference speaker-time, close to the fit median of 41.5%. Test: {n["severe"]}/{n["n"]} severe, {n["broad"]}/{n["n"]} broad, and {n["directly_correctable"]}/{n["n"]} with a directly beneficial offered speaker edit. Severity and existence of a feasible correction measure different properties.')
    r.table(['Detector','TP / FP / FN / TN','Fixed FPR','Fixed recall','Recall at 10% FPR'],[[MOD[m],'/'.join(str(A[m][k]) for k in ('TP','FP','FN','TN')),pct(A[m]['FPR']),pct(A[m]['recall']),pct(A[m]['matched_recall'])] for m in MODES],[129,111,75,75,103])
    r.p('Rates in the table are percentages. Fixed thresholds were chosen on the three calibration meetings at FPR ≤10%. The separately reported test ROC ordinate randomizes between operating points; it is a diagnostic and does not set a deployment threshold.')
    for k,v in J['paired_recall_differences'].items():
        r.p(f'{k}: paired recall difference at identical FPR {fmt(v["point"],100,1)} percentage points (meeting-bootstrap 95% interval {fmt(v["lo"],100,1)}, {fmt(v["hi"],100,1)}).')
    r.p(f'At frozen operating points, the LLM-only detector found {len(J["unique_detected"]["llm"])} severe blocks missed by acoustic + spatial; fusion found {len(J["unique_detected"]["as_llm"])}. Different realized test false-alarm rates make these counts descriptive. Fit predictors are L2-regularized logistic regressions; the LLM-only alarm score is one minus its KEEP probability.')
    page(r,'B | Physical verification of proposed changes')
    for proposer in ('llm','as'):
        r.h('LLM proposals' if proposer=='llm' else 'Physical-only proposals through identical gates',2)
        r.table(['Gate','Speaker edits TP / FP / FN / TN','Missing flags TP / FP / FN / TN','Net error saved (s)'],[[gate,*['/'.join(str(J['structural_and_missing'][proposer+'/'+gate][t][k]) for k in ('TP','FP','FN','TN')) for t in ('speaker_edits','missing_flags')],fmt(B[proposer+'/'+gate]['gain_s'])] for gate in ('ungated','ac','sp','as')],[75,152,160,106])
    q=J['Q2']
    r.p(f'An edit is useful if it saves more than 0.10 reference error seconds; a missing-speaker flag is valid if the raw block misses at least 0.30 speaker-seconds. An accepted flag does not correct a segment. UNCERTAIN and REJECT are both unaccepted in the binary matrix. For identical LLM edit proposals, adding spatial evidence saved {q["false_accepts_saved"]} false acceptances relative to acoustic verification (paired 95% interval {fmt(q["ci"]["lo"])}, {fmt(q["ci"]["hi"])}). Retained useful edits: {pct(q["retention"])}%. A missing denominator is shown with a dash.')
    q=B['llm/as'];r.p(f'LLM + joint verifier recovered {q["recovered_s"]:.2f} previously incorrect speaker-seconds and damaged {q["damage_s"]:.2f} previously correct speaker-seconds; confusion reduction {q["cf_reduction_s"]:.2f} speaker-seconds. Confusion matrices are conditional on non-KEEP proposals, with counts by action and block saved in B_events.json.')
    page(r,'C | Budgeted selective recheck')
    r.p(f'Primary allowance {budget:.3f} additional processing seconds per meeting. Each policy gets the same baseline and cap. Fixed-arm processing uses the {f["always"]} arm selected on development and tries every block chronologically while budget permits. At the unrestricted cap it executed {u["always"]["calls"]}/60; at the primary cap it executed {p["always"]["calls"]}/60. A causal policy reserves dev-derived cost before each operation and charges actual measured past costs. Total warm work includes the shared first pass. No deployable selector sees the outcomes of unchosen actions.')
    shown=['unchanged','always','always_spatialnet','confidence','physical','llm_guided','verify_only','full_no_llm','full_no_spatial','full','oracle_recheck','oracle_joint']
    r.table(['Policy','Checks','Net s','Damage s','DER %','WER %','Macro recall %','RTF'],[[NAMES[k],p[k]['calls'],fmt(p[k]['gain_s']),fmt(p[k]['damage_s']),pct(p[k]['DER']),pct(p[k]['WER']),pct(p[k]['speaker_macro_recall']),fmt(p[k]['RTF'])] for k in shown],[113,39,48,56,55,55,73,54])
    r.p('Net uses the frozen raw Hungarian map on the scored excerpt; DER and speaker macro recall optimally rematch each final system and include overlap, zero collar, 10 ms frames. Miss, confusion and false-alarm contributions can move independently. Unmatched newly created tracks cannot earn fixed-map credit. WER is block-concatenated chronological single-stream WER, scored by reference-word midpoint, with equal punctuation/case normalization. It can exceed 100% from insertions. Statistics, including edits, measured costs and realized action budgets, are available in compute.csv and C_events.json.')
    r.fig(FIG.name)
    page(r,'Efficiency, paired evidence and failure cases')
    z=p['full'];r.p(f'At the primary budget full SCOPE recovered {z["recovered_s"]:.2f} speaker-seconds, damaged {z["damage_s"]:.2f}, improved {z["improved_blocks"]} blocks and worsened {z["worsened_blocks"]}. Measured post-block processing latency p50/p95 {z["latency_p50"]:.2f}/{z["latency_p95"]:.2f} s, plus up to 10 s block collection. Local LLM use: {z["input_tokens"]} input tokens, {z["output_tokens"]} selected tokens; external API charge zero. Actual seconds include tokenization and synchronous model forward. Cold loading, queueing and device I/O outside measured stages are excluded.')
    r.p(f'Covered operations of full SCOPE are estimated at {z["flops_covered"]/1e12:.2f} TFLOPs for the cohort. Torch dispatched operations were counted on a fit meeting for Community-1 prefix lengths and SpatialNet, XLA costs for the PhaseCoder shape; Qwen projection work uses actual token counts. These are partial estimates. Complete end-to-end FLOPs are unavailable for opaque CTranslate2 kernels, decoding and host operations. Budget decisions and RTF use measured time, including Whisper. This shared-host offline replay estimates policy cost; it does not measure a continuously deployed system.')
    for k,v in J['paired_net_differences_s'].items():
        r.p(f'Full minus {NAMES[k]}: {fmt(v["point"])} speaker-s saved (95% paired meeting bootstrap {fmt(v["lo"])}, {fmt(v["hi"])}).')
    for k,v in J['cases'].items():
        r.p(f'{k.replace("_"," ")} • {v["id"]}, anchor {v["absolute_audio_start"]:.2f}–{v["absolute_audio_end"]:.2f} s, estimated {v["estimated_speaker"]}. LLM {v["LLM"]}, direct edit gain {v["edit_net_s"]:+.2f} s, mic arm {v["channel_gain_s"]:+.2f} s, SpatialNet {v["spatialnet_gain_s"]:+.2f} s. Cases selected after scoring for diagnosis.')
    page(r,'Prior work, interpretation and next decision')
    r.p('DiarizationLM already uses lexical history for speaker-label correction. SEAL already conditions constrained language-model correction on acoustic evidence. The NOTSOFAR three-stage spatial system already uses separation, spatial clustering and ASR filtering. Interactive real-time correction has also used LLM assistance with human feedback. Combining components alone establishes no novelty. A defensible distinction would require reference-free identification of physically verifiable errors and useful active processing under a shared cost and damage constraint.')
    for title,url in [('DiarizationLM','https://arxiv.org/abs/2401.03506'),('SEAL','https://cdn.amazon.science/22/14/0ebc502745a5990284ca1f4b08dc/seal-speaker-error-correction-using-acoustic-conditioned-large-language-models.pdf'),('Modular spatial diarization on NOTSOFAR','https://arxiv.org/abs/2409.16803'),('Interactive real-time correction','https://arxiv.org/abs/2509.18377'),('Released Community-1 framework','https://huggingface.co/pyannote/speaker-diarization-community-1')]:link(r,title,url)
    r.p('The pilot objective is to reduce assigned speaker-time error subject to a per-meeting compute budget while tracking damage to previously correct speech. The joint oracle solves the multiple-choice budget problem with known outcomes; its action set includes free direct edits and both spatial arms. The recheck oracle permits only KEEP or the two measured processing arms. Neither is a deployable scheduler.')
    r.p('A production design or RL scheduler is unwarranted unless the predeclared incremental endpoints replicate on entirely unexposed meetings. If speaker edits are rare, first establish enough naturally occurring, directly correctable cases on development while retaining an unselected evaluation stream. If verification rejects most edits or a single fixed mic wins, compare that simpler system first. More difficult independent tests should retain explicit lookahead, cost and damage accounting.')
    checks=read(E/'checks.json')
    r.h('What the pilot supports',2)
    r.p(f'Only {checks["severe_and_editable"]} of {n["severe"]} high-error blocks had an available speaker edit that helped. Across all blocks, {n["directly_correctable"]} of {n["n"]} had such an edit. The acoustic and spatial detector and its LLM fusion both achieved {pct(A["as"]["matched_recall"])}% recall at 10% FPR. The acoustic verifier already prevented all {J["structural_and_missing"]["llm/ungated"]["speaker_edits"]["FP"]} unhelpful speaker edits. Retention rests on a single useful LLM proposal. This cohort gives little power to establish a smaller spatial verification benefit.')
    r.p(f'At the registered cost cap, verification without reprocessing saved {p["verify_only"]["gain_s"]:.2f} speaker-seconds and full SCOPE saved {p["full"]["gain_s"]:.2f}. The attainable joint oracle gain was {p["oracle_joint"]["gain_s"]:.2f}; the oracle could see both damage and benefit before acting. More actions were physically possible than the causal decision could select profitably. No architecture commitment follows from that upper bound.')
    r.p(f'Cost audit: {p["full"]["overshoots"]}/6 full-policy meetings exceeded the primary cap. Each meeting received its full allowance at the start, without replenishment. Removing an unused spatial cost reservation in the no-spatial ablation changed {len(checks["no_spatial_reserve_action_differences"])} actions over all budgets. The audit verified {checks["prompts_verified"]} prompt hashes and reconciled all {checks["decision_records_verified"]} policy records. The six-session intervals do not correct for prior cohort exposure. A second ASR timing capture on one test meeting changed no recognized words, action menus or LLM inputs.')
    r.p('The figure uses the local MobiSys/MobiCom collection as a design reference for paired panels, compact legends, shared units and direct axis labels. Source rows, code, cohort and cost profiles are stored under results/scope and experiments/scope. All six frozen checkpoint hashes are in the preceding independent audit receipt.')
    r.finish()
if __name__=='__main__':main()
