"""Final 8-model table of the 2026-12-02 directive (one row per model, the 20 fields the directive lists).

Descriptive fields are written here from the records named in each row (RESEARCH_BASELINE_STATUS.md, evidence/inputs/*.json,
PROTOCOL.md). The numeric difference fields are computed from the result tables, never typed:
  STRICT rows        master_evaluation.csv (status PASS)                      community, diarizen, dixtral, dicow
  PAPER-FAITHFUL     research_baseline/paper_faithful/<model>_20261202.csv   spatex, lseend, nemotron, phasecoder
Output: research_baseline/paper_faithful/FINAL_MODEL_TABLE_20261202.csv
Usage: python3 recipes/final_model_table_20261202.py
"""
import csv
from pathlib import Path

base = Path(__file__).resolve().parents[1]
PF = base / 'research_baseline/paper_faithful'
OUT = PF / 'FINAL_MODEL_TABLE_20261202.csv'
FIELDS = ['model', 'implementation_status', 'strict_status', 'paper_faithful_status', 'official_checkpoint',
          'official_dataset', 'evaluation_conditions', 'paper_performance', 'our_performance', 'absolute_difference',
          'relative_difference', 'deviations_from_official', 'latency', 'rtf', 'peak_vram', 'supported_speakers',
          'input_output_format', 'rerun_command', 'independent_verification', 'limitations']


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def summarise(pairs, unit):
    """pairs: (paper, ours). Returns the absolute-difference range and the largest relative difference."""
    pairs = [(p, o) for p, o in pairs if p is not None and o is not None]
    assert pairs
    d = [o - p for p, o in pairs]
    r = [100 * (o - p) / p for p, o in pairs if p]
    return ('%d cells: %+.3f .. %+.3f %s (max |d| %.3f)' % (len(d), min(d), max(d), unit, max(abs(x) for x in d)),
            'max |rel| %.2f %%' % max(abs(x) for x in r))


def master(model):
    rows = [r for r in csv.DictReader(open(base / 'master_evaluation.csv')) if r['model'] == model and r['status'] == 'PASS']
    return summarise([(num(r['published_score']), num(r['environment_a_score'])) for r in rows], 'points')


def pf(name, keep, unit, paper='paper_value', ours='ours_A'):
    rows = [r for r in csv.DictReader(open(PF / name)) if keep(r)]
    return summarise([(num(r[paper]), num(r[ours])) for r in rows], unit)


ROWS = [
    dict(model='pyannote Community-1', diff=lambda: master('community'),
         implementation_status='IMPLEMENTATION COMPLETE',
         strict_status='STRICT READY (6 PASS; frozen, re-audited)',
         paper_faithful_status='yes (the Strict path is the paper-faithful path)',
         official_checkpoint='yes: pyannote/speaker-diarization-community-1 @3533c8cf',
         official_dataset='yes: AMI SDM/IHM, AISHELL-4, AliMeeting, VoxConverse v0.3, AVA-AVD (input definitions of AISHELL-4, AliMeeting, AVA-AVD registered post hoc)',
         evaluation_conditions='DER %, collar 0, overlap scored, full test sets',
         paper_performance='19.9 / 17.0 / 11.7 / 20.3 / 11.2 / 44.6',
         our_performance='19.909 / 17.049 / 11.691 / 20.321 / 11.143 / 44.611 (A = B)',
         deviations_from_official='none in code (pyannote-audio 4.0.0 a1ed3bb unmodified)',
         latency='offline (whole recording)', rtf='GPU RTF ~0.055', peak_vram='~3.2 GB',
         supported_speakers='unbounded (VBx clustering); 3 speakers / 2 simultaneous per 10 s window',
         input_output_format='mono 16 kHz WAV -> RTTM',
         rerun_command='python3 tools/reproduce.py community',
         independent_verification='independent re-audit VERIFIED; acceptance 0 approved-scope failures',
         limitations='RAMC withdrawn; MSDWild MISMATCH; Ego4D waits for the licence key'),
    dict(model='DiariZen (s80-md, v2)', diff=lambda: master('diarizen'),
         implementation_status='IMPLEMENTATION COMPLETE',
         strict_status='STRICT READY (10 PASS; frozen, re-audited)',
         paper_faithful_status='yes',
         official_checkpoint='yes: BUT-FIT/diarizen-wavlm-large-s80-md @6285693d, v2 @027b3e22',
         official_dataset='yes: AMI SDM, AliMeeting, NOTSOFAR-1 SC, MSDWild few.val, VoxConverse v0.3',
         evaluation_conditions='DER %, collar 0, overlap scored, 16 s window, 2- and 4-speaker-overlap checkpoints',
         paper_performance='AMI 14.0 / 13.9, AliMeeting 12.5 / 10.8, NOTSOFAR 17.9 / 16.7, MSDWild 15.6 / 15.8, VoxConverse 9.2 / 9.1',
         our_performance='13.987 / 13.921, 12.485 / 10.745, 17.888 / 16.728, 15.580 / 15.749, 9.187 / 9.162 (A = B)',
         deviations_from_official='torch 2.8 (release pin 2.1.1); segmentation batch 32; expandable_segments allocator',
         latency='offline (whole recording)', rtf='0.021-0.026', peak_vram='13.7-14.1 GB (GPU alone)',
         supported_speakers='unbounded (VBx); 2 (s80-md) / 4 (v2) per 16 s window',
         input_output_format='mono 16 kHz WAV -> RTTM',
         rerun_command='python3 recipes/ami.py <model> <corpus> <out> --resume',
         independent_verification='independent re-audit VERIFIED',
         limitations='NOTSOFAR reference and MSDWild UEM registered post hoc; AISHELL-4 and others outside the approved scope MISMATCH/BLOCKED'),
    dict(model='Dixtral (Dixtral_QA)', diff=lambda: master('dixtral'),
         implementation_status='IMPLEMENTATION COMPLETE',
         strict_status='STRICT READY (3 PASS; frozen, re-audited)',
         paper_faithful_status='yes',
         official_checkpoint='yes: BUT-FIT/Dixtral_QA @83d1ee56',
         official_dataset='yes: LibriSpeechMix 1/2/3 speakers (test-clean)',
         evaluation_conditions='cpWER %, oracle diarization, target-speaker transcription (Table 3)',
         paper_performance='2.2 / 3.1 / 5.6',
         our_performance='2.154 / 3.103 / 5.604 (A = B)',
         deviations_from_official='one process instead of the 8-process torchrun',
         latency='offline', rtf='0.047-0.082', peak_vram='>= 10 GB',
         supported_speakers='validated up to 3 (model limit unpublished)',
         input_output_format='mono 16 kHz + oracle diarization -> per-speaker transcripts',
         rerun_command='python3 -u tools/run_dixtral_asr.py --pinned-runtime lsmix-1 lsmix-2 lsmix-3',
         independent_verification='independent re-audit VERIFIED',
         limitations='always needs oracle diarization; NOTSOFAR and AMI rows MISMATCH'),
    dict(model='DiCoW v3.3', diff=lambda: master('dicow'),
         implementation_status='IMPLEMENTATION COMPLETE',
         strict_status='STRICT READY (8 approved, 16 PASS in total; frozen, re-audited)',
         paper_faithful_status='yes',
         official_checkpoint='yes: BUT-FIT/DiCoW_v3_3 @c34b64d9',
         official_dataset='yes: AMI SDM / IHM-mix, LibriSpeechMix 1-3, Libri2Mix, Libri3Mix',
         evaluation_conditions='tcpWER %, collar 5 s, oracle and DiariZen segmentations',
         paper_performance='AMI SDM 14.5 (oracle) / 18.6 (DiariZen), IHM-mix 11.0 / 15.2, LSMix, Libri2Mix, Libri3Mix (16 cells)',
         our_performance='AMI SDM 14.430 / 18.581, IHM-mix 10.983 / 15.256, ... (A = B; all 16 in master_evaluation.csv)',
         deviations_from_official='one process instead of 8',
         latency='offline, 30 s windows', rtf='0.108-0.151', peak_vram='13.4-15.4 GB',
         supported_speakers='follows the diarization input (one target speaker per request)',
         input_output_format='mono 16 kHz + diarization mask -> time-stamped transcripts',
         rerun_command='python3 -u tools/dicow_official_full.py dicow-<split>-<...> --installation a',
         independent_verification='independent re-audit VERIFIED',
         limitations='AMI SDM DiariZen PASS uses the paper value 18.6 (the card says 18.7, outside 0.10); weak on fully overlapped 2+ speakers'),
    dict(model='NVIDIA Nemotron-3-Diarization',
         diff=lambda: pf('nemotron_20261202.csv', lambda r: r['metric'] == 'DER_percent' and r['ours_A'] != ''
                         and r['paper_value'] != '' and 'spk' not in r['paper_condition'], 'DER points'),
         implementation_status='IMPLEMENTATION COMPLETE (all 24 zero-cost card conditions, both stacks)',
         strict_status='not READY (card command not runnable unmodified on 16 GB; 4 Track B MISMATCH rows unchanged; criteria unchanged)',
         paper_faithful_status='yes (NOTSOFAR-1 card command literal; AMI/AliMeeting via a route proven bitwise equal to the card batch composition)',
         official_checkpoint='yes: nvidia/Nemotron-3-Diarization @52a43267 (.nemo 867c53f5...), NeMo 9b3fd80 e2e_diarize_speech.py',
         official_dataset='yes: AMI Test SDM/MHM, AliMeeting Test Far, NOTSOFAR-1 SC; own headset sums for AliMeeting Near and NOTSOFAR-1 MHM (official mix unpublished); DIHARD III / CALLHOME paid',
         evaluation_conditions='DER % collar 0 (card scorer), SCA % and speaker-count MAE, 4 latencies 30.4 / 1.04 / 0.64 / 0.32 s, bf16, batch 32',
         paper_performance='e.g. AMI SDM 11.14 / 12.80 / 13.06 / 12.95; NOTSOFAR-1 MHM 6.77 / 7.70 / 7.99 / 8.65',
         our_performance='AMI SDM A 11.110 / 12.815 / 13.176 / 13.392 (B 11.128 / 12.697 / 13.080 / 13.089); NOTSOFAR-1 MHM A 6.757 / 7.790 / 8.027 / 8.575; '
                         'DER within 0.10 in both stacks for 19/24 conditions; SCA/MAE equal to the card in 15/24',
         deviations_from_official='16 GB tensor-lifetime patch (tools/nemotron_lean_frontend.py, same operations) or the equal max_batch_dur=3000 route for AMI/AliMeeting; '
                                  'AliMeeting Far channel 0; own headset sums; explicit default arguments; expandable_segments; RTX 5080 vs card RTX PRO 5000',
         latency='streaming; input buffer latency 30.4 / 1.04 / 0.64 / 0.32 s; step 9-12 ms (single stream)',
         rtf='RTFx batch 1 eager 303 / 52 / 39 / 24 (A); batch 32 eager 6780 / 422 / 285 / 144 (A)',
         peak_vram='card batching on AMI/AliMeeting 13.84-13.89 GiB (patched); 3000 route 5.6 GiB; NOTSOFAR-1 9.07 GiB; single stream ~1.5 GiB',
         supported_speakers='up to 8 (8 fixed output tracks, multi-label); validated AMI 4, AliMeeting up to 4, NOTSOFAR-1 3-7',
         input_output_format='mono 16 kHz WAV manifest -> [T, 8] speaker probabilities (10 ms) + RTTM',
         rerun_command='bash recipes/nemotron_paperfaithful_20261202_gpu.sh; python3 tools/nemotron_paperfaithful_summary_20261202.py',
         independent_verification='two official stacks (cu13 A, cu12 B); feature-level checks bitwise on all 10 stack x channel pairs; 31/32 end-to-end runs bitwise equal to the stored runs',
         limitations='AMI SDM low-latency and NOTSOFAR-1 SC rows outside 0.10 in one stack; SCA differs in 9/24; DIHARD III and CALLHOME need paid LDC audio; compiled-mode RTFx not measured'),
    dict(model='LS-EEND (AMI checkpoint)',
         diff=lambda: pf('lseend_20261202.csv', lambda r: 'max_speakers 5' in r['component'] and 'raw' in r['paper_condition'],
                         'DER points'),
         implementation_status='IMPLEMENTATION COMPLETE',
         strict_status='MISMATCH (criteria unchanged)',
         paper_faithful_status='yes (registered 01:59: sox -R lineage resampling, max_speakers 5 by the paper rule)',
         official_checkpoint='yes: released ami.ckpt (5b1df8f0...); not shown to be the Table VII model',
         official_dataset='yes: AMI Mix-Headset eval 16 / dev 18 meetings; BUT only_words RTTMs (authors\' files unpublished)',
         evaluation_conditions='DER %, official metrics.py at 10 ms, collar 0, overlap scored, threshold 0.5, median 1; raw and oracle SAD',
         paper_performance='eval 20.76 / dev 20.97 (oracle SAD 16.66 / 16.74)',
         our_performance='eval 20.993 / dev 21.451 (oracle SAD 17.306 / 17.837); MS/FA/SC eval 11.48/3.81/5.69, dev 9.70/4.98/6.77; '
                         'official config S=4: 21.130 / 21.287; S=8: 20.562 / 21.984 (A = B byte-identical)',
         deviations_from_official='decoder key rename (as streaming_infer_dia.py:128-129); oracle-SAD patch; metrics.py via gen_ref; '
                                  '8 kHz conversion from the code lineage; BUT reference; CPU 1 thread; max_speakers 5 vs YAML 4',
         latency='frame-online model (~0.97 s look-ahead); scored offline', rtf='CPU 1 thread 0.015-0.025', peak_vram='none (CPU); peak RSS 4.7-7.3 GiB',
         supported_speakers='max_speakers 5 at test (4 in the release YAML; AMI checkpoint)',
         input_output_format='mono 8 kHz PCM16 (converted from 16 kHz) -> frame posteriors -> RTTM / DER',
         rerun_command='bash recipes/lseend_paperfaithful_20261202.sh; lseend_paperfaithful_20261202.py collect; lseend_paperfaithful_20261202_record.py',
         independent_verification='installations A and B byte-identical (PCM, predictions, DER components); dither diagnostic (3 draws)',
         limitations='CALLHOME, DIHARD II/III and simulated sets need paid LDC data; ablation checkpoints unreleased; dev unstable under dither (ES2011d 29-47 %)'),
    dict(model='SPATEX (variable-array, epoch 85)',
         diff=lambda: pf('spatex_official_20261202.csv', lambda r: True, 'metric units', paper='paper', ours='A'),
         implementation_status='IMPLEMENTATION COMPLETE (variable-array); fixed-array retraining HARDWARE-BLOCKED',
         strict_status='not READY (untoleranced rows dIPD/dITD/dILD/PESQ/Pres@5; 2026-12-01 decision kept; master unchanged)',
         paper_faithful_status='yes (authors\' released test sets, released checkpoint, official evaluators)',
         official_checkpoint='yes: spatex_variable.pt epoch 85 (99d87335...); fixed-array 97.pt unreleased',
         official_dataset='yes: Heiheihaha17/SPATEX-testsets @e644e84, 7 sets, 3,500 scenes',
         evaluation_conditions='run_testsets --paper_metrics and eval_doa_preservation (offset 0; +-5/10/15 deg); 9-10 mic sets with loader budget 9/10',
         paper_performance='Table 1-3, Figure 2 (31 cells): e.g. 4ch 12.9, 2-8 matched 14.23, 9-10 unmatched 15.98 SI-SNRi',
         our_performance='12.898 / 14.231 / 15.970 SI-SNRi; all 19 toleranced values inside 0.10 (A = B byte-identical)',
         deviations_from_official='9/10-mic loader budget (no official command); soundfile backend for 9-channel WAVs; n_workers 0; torch 2.8',
         latency='offline (whole 2 s scene)', rtf='GPU RTF 0.04-0.16 (earlier measurement)', peak_vram='~12.4 GB (run_testsets batch 8), 4-5 GB (DOA runs)',
         supported_speakers='one target per call (trained with 1 target + 2 interferers); 2-10 microphones evaluated',
         input_output_format='multichannel 8 kHz WAV + microphone coordinates + oracle target DOA -> multichannel target estimate',
         rerun_command='bash recipes/spatex_official_20261202_labels.sh; bash recipes/spatex_official_20261202_gpu.sh; python3 recipes/spatex_official_20261202_collect.py',
         independent_verification='CPU torch 2.4.1 pact.infer + own numpy SI-SNR on 175 scenes (|d| mean 0.008-0.020 dB); per-scene match with the authors\' exports',
         limitations='fixed-array model (Table 3 fixed-4, Figure 2 fixed curves) not reproduced: checkpoint unreleased, retraining OOM on 16 GB; dITD +0.27..+0.46 from GCC-PHAT lag ties'),
    dict(model='PhaseCoder',
         diff=lambda: pf('phasecoder_20261202.csv', lambda r: r['track'] == 'PAPER_FAITHFUL_RAW' and r['model'] == 'PhaseCoder'
                         and r['ours_A'] != '', 'deg / %'),
         implementation_status='COMPONENT COMPLETE (6M encoder only); 1.5M encoder INCOMPLETE; Gemma LLM INCOMPLETE; system INCOMPLETE',
         strict_status='BLOCKED (7 conditions; evaluation lists, speech-frame rule, 1.5M checkpoint unpublished)',
         paper_faithful_status='6M RAW yes; 6M GAIN no (research condition); 1.5M and LLM no',
         official_checkpoint='6M yes (google-deepmind/phasecoder 7db2e47c); 1.5M, projector, LoRA unreleased',
         official_dataset='yes: LOCATA Task 1/2/3 (all public, Task 2 = 15 vs paper 14), RSL2019 dev (25,920) / test (80)',
         evaluation_conditions='MAE deg / Acc@10 % on speech frames with a direction, per-recording mean; RAW and frozen causal GAIN separately',
         paper_performance='RSL dev 4.33 / 95.54, RSL test 11.63 / 82.31, LOCATA 7.44 / 86.96, Task 3 9.85',
         our_performance='RAW 4.61 / 97.99, 10.26 / 83.38, 3.82 / 92.59 (recall 12.2 %), 5.67; GAIN 4.61 / 98.05, 12.44 / 80.79, 5.87 / 87.04, 6.67 (A = B bitwise)',
         deviations_from_official='registered speech-frame rule and averaging (unpublished); full public populations; grid origin -180 deg; RSL axes; GAIN is a research addition',
         latency='250 ms blocks (causal gain uses the past only)', rtf='CPU, 13-29 ms per 250 ms frame (earlier measurement)', peak_vram='none (CPU)',
         supported_speakers='one direction per frame',
         input_output_format='multichannel 16 kHz + microphone coordinates -> 38-way azimuth class per 250 ms (class 37 = no source)',
         rerun_command='bash recipes/phasecoder_paperfaithful_fetch_20261202.sh; recipes/phasecoder_paperfaithful_20261202.py infer-locata|infer-rsl --label A|B, score, params; recipes/phasecoder_paperfaithful_record_20261202.py',
         independent_verification='installations A and B bit-identical on 245,299 frames; scorer equals the reviewed frame metric on LOCATA',
         limitations='RAW localizes only 12.2 % of LOCATA speech frames; 1.5M needs unpublished training data and 6-12 GPU h; Gemma gated (licence) and needs an 80 GB GPU'),
]


def main():
    out = []
    for r in ROWS:
        row = {k: r.get(k, '') for k in FIELDS}
        if r['diff'] is not None:
            row['absolute_difference'], row['relative_difference'] = r['diff']()
        out.append(row)
    with open(OUT, 'w', newline='') as stream:
        w = csv.DictWriter(stream, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(out)
    for row in out:
        print('%-36s %s | %s' % (row['model'], row['absolute_difference'], row['relative_difference']))
    print(len(out), 'rows ->', OUT)


if __name__ == '__main__':
    main()
