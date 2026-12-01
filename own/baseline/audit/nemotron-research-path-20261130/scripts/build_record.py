"""Write evidence/inputs/nemotron-research-path-20261130.json (PHASE 5 item 5) from sources and the timing outputs."""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
BASE = HERE.parents[1]
REC = BASE / 'evidence/inputs/nemotron-research-path-20261130.json'
SETTINGS = {'30.4': (264, 40, 340, 40, 300), '1.04': (264, 264, 9, 4, 222), '0.64': (264, 264, 6, 2, 222), '0.32': (264, 264, 3, 1, 222)}
PAPER_RTFX_B1_EAGER = {'30.4': 1340, '1.04': 38, '0.32': 12.5}  # docs/nemotron.pdf (2611.12246v1) Table 2, RTX PRO 5000 Blackwell, bf16

latencies = {}
for lat, (spk, fifo, chunk, rc, upd) in SETTINGS.items():
    t = HERE / 'out' / f'timing-{lat}' / 'timing.json'
    timing = None
    if t.is_file():
        d = json.loads(t.read_text())
        timing = {k: d[k] for k in ('meeting', 'audio_duration_s', 'torch', 'cuda', 'gpu', 'wall_total_s', 'wall_script_s', 'test_batch_wall_s',
                                    'steps', 'warmup_steps_excluded', 'step_ms', 'chunk_duration_s', 'step_rtf_median', 'step_rtf_p99',
                                    'rtf_steps', 'rtf_test_batch', 'memory')}
        timing['rtfx_steps'] = 1 / d['rtf_steps'] if d['rtf_steps'] else None
        st = d['step_times_ms']
        timing['steady_rtf_after_warmup'] = d['step_sum_after_warmup_s'] / (d['audio_duration_s'] * (len(st) - 5) / len(st))
        timing['spikes_over_50ms_after_warmup'] = [[i, x] for i, x in enumerate(st) if i >= 5 and x > 50]
        timing['spike_note'] = ('isolated stalls, mostly in the first ~1-10 s of audio while the FIFO and speaker cache are still growing '
                                '(new encoder input shapes); the 0.64 s run also has one at step 1304 (cause not isolated). Each '
                                'exceeds the chunk duration once; p99 stays below 14 ms after warm-up.')
        timing['timing_json_sha256'] = hashlib.sha256(t.read_bytes()).hexdigest()
        timing['paper_rtfx_batch1_eager'] = PAPER_RTFX_B1_EAGER.get(lat)
    latencies[lat] = dict(
        spkcache_len=spk, fifo_len=fifo, chunk_len=chunk, chunk_right_context=rc, chunk_left_context=0, spkcache_update_period=upd,
        frame_s=0.08,
        chunk_s=round(chunk * 0.08, 4), right_context_s=round(rc * 0.08, 4), fifo_s=round(fifo * 0.08, 4), spkcache_s=round(spk * 0.08, 4),
        input_buffer_latency_s=round((chunk + rc) * 0.08, 4),
        lookahead_s=dict(oldest_frame_of_chunk=round((chunk + rc) * 0.08 + 0.0025, 4), newest_frame_of_chunk=round(rc * 0.08 + 0.0025, 4),
                         mean_over_frames=round((rc + chunk / 2) * 0.08 + 0.0025, 4)),
        update_every_s=round(chunk * 0.08, 4),
        encoder_input_frames_max=spk + fifo + chunk + rc,
        timing=timing)

record = dict(
    title='Nemotron 3 Diarization research path facts (PHASE 5 item 5; diagnostics, nothing scored)',
    date='2026-11-30',
    registration="PROTOCOL.md 'Registered 2026-11-30 23:03 KST: PHASE 5' item 5 (commit 8fa6ca4f8)",
    sources=dict(recipe='recipes/nemotron.py:57 (fifo, chunk, right, update per latency; spkcache_len=264, chunk_left_context=0)',
                 card='models/nemotron/README.md @52a4326 lines 151-159 (latency table and Input Buffer Latency note), 366 ([T, 8] output), 18 (up to eight speakers)',
                 nemo='NeMo 9b3fd80: sortformer_modules.py:270-313 streaming_feat_loader, 972-1050 streaming_update (synchronous: "Should be used for training and evaluation, not for real streaming applications", :976); sortformer_diar_models.py:879 (peak normalisation only when not streaming), 882-888 (max_batch_dur), 1084-1230 forward_streaming; features.py:454-463 (STFT center=True, constant pad), 648 (pre-emphasis), 702-706 (normalisation: none for "NA")',
                 checkpoint_config='Nemotron-3-Diarization.nemo model_config.yaml: streaming_mode true, high_resolution true, output_subsampling_factor 1 (10 ms output), max_num_of_spks 8, preprocessor n_fft 512 / window 25 ms (400 samples, hann) / stride 10 ms / normalize NA / dither 1e-5 (training only), encoder 31-layer Transformer, attn_mode full, feature_stacking x8 (80 ms frames), chunk_left_context 0'),
    streaming=dict(
        latencies=latencies,
        definitions=dict(
            input_buffer_latency='card README.md:159: (CHUNK_LEN + RIGHT_CONTEXT) x 80 ms, excluding compute',
            lookahead='future audio visible to the model for a frame: the rest of its chunk plus the right context, plus 2.5 ms of STFT window overhang (last feature frame centred at boundary-10 ms, hann support +-12.5 ms)',
            past_context='encoder input per step = [speaker cache (<= spkcache_len compressed 80 ms frames selected from all history), FIFO (<= fifo_len most recent frames), chunk, right context]; left context 0 frames; full self-attention over that input only'),
        whole_recording_visibility=dict(
            verdict='No setting lets the model see beyond chunk + right context (+2.5 ms).',
            featurizer=("The official evaluation computes the Mel features of each whole (batch-padded) recording once (process_signal), then "
                        "slices them into chunks. The featurizer is frame-local: pre-emphasis looks 1 sample back, the STFT window spans "
                        "+-12.5 ms around each 10 ms frame, there is no normalisation (normalize NA -> features.py:702-706 no-op), and the "
                        "batch peak normalisation is skipped in streaming mode (sortformer_diar_models.py:879). Masking beyond each "
                        "recording's length uses pad_value. Each frame's features are therefore identical to a chunk-wise causal front "
                        "end with 12.5 ms look-ahead; dither is training-only."),
            max_batch_dur='Only changes how that frame-local feature computation is split along the batch axis (sortformer_diar_models.py:882-888); measured bitwise neutral (4-meeting test cu13; full-condition features cu12; NOTSOFAR-1 SC card command cu13).',
            batch_padding=("Recordings in a batch are padded to the longest; streaming_update and the cache operate per batch row "
                           "(no cross-row reduction), so no information crosses recordings. Batch composition still changes outputs "
                           "numerically (e.g. ES2004a: 4,448 decision frames between a 4- and a 16-meeting batch, evidence/inputs/"
                           "nemotron-batching-equivalence-subset4.json), consistent with shape-dependent bf16 GEMM kernels; a single "
                           "stream (batch 1) is therefore not bit-identical to the batched card evaluation."),
            evaluation_mode='The card evaluation uses the synchronous batched path (async_streaming=false), which the code labels for evaluation, not real streaming; for one stream both paths have the same causal structure.')),
    max_speakers=dict(value=8, sources=['card README.md:18 "handles up to eight speakers"', 'card README.md:366 output [T, 8]',
                                        'checkpoint model_config.yaml max_num_of_spks 8, sortformer_modules num_spks 8',
                                        'every stored predictions.pt has 8 speaker columns (num_speakers 8 in its metadata)',
                                        'paper 2611.12246v1: training mixtures 1-8 speakers'],
                      note='A recording with more than 8 speakers cannot be fully represented (e.g. DIHARD III 9-speaker files).'),
    card_command_memory=dict(
        definition='Card command = default max_batch_dur 36000 with batch_size 32 (one batch per condition); peak = feature-extraction stage (STFT of the largest card sub-batch); the streaming stage afterwards needs about 5.6 GiB at batch 16 (control-default memory.json).',
        per_condition_gib={
            'AMI SDM': dict(card_sub_batches=[[0, 12], [12, 16]], allocated_peak=21.444, source='evidence/inputs/nemotron-full-batch-features-nemo-official-cu13-sdm-30.4-cu12.json (unified memory, cu12)'),
            'AMI MHM': dict(card_sub_batches=[[0, 12], [12, 16]], allocated_peak=21.444, source='...-ihm-30.4-cu12.json'),
            'AliMeeting Far': dict(card_sub_batches=[[0, 17], [17, 20]], allocated_peak=21.061, source='...-ali-far-30.4-cu12.json'),
            'AliMeeting Near': dict(card_sub_batches=[[0, 17], [17, 20]], allocated_peak=21.053, source='...-ali-near-30.4-cu12.json'),
            'NOTSOFAR-1 SC': dict(card_sub_batches='never split (<= 32 x 479 s)', allocated_peak=9.068, reserved_peak=9.756,
                                  source='outputs/nemo-card-card-default-cu1{2,3}-nsf-sc-*/memory.json (whole card command, default allocator, all four latencies)'),
            'NOTSOFAR-1 MHM': dict(allocated_peak=None, note='not measured; same 160 session durations as SC, so the same ~9.1 GiB is expected')},
        oom_records=['logs/nemo-official-cu13-sdm-30.4-literal.log (2026-11-28 16:42 and 16:50): "Tried to allocate 6.80 GiB ... this process has 8.40 GiB memory in use ... 7.88 GiB is allocated by PyTorch" (complex STFT of the first 12-meeting sub-batch; a second 6.80 GiB magnitude tensor follows while the first is alive: 7.88 + 6.80 + 6.80 = 21.5 GiB, matching the measured 21.44)',
                     'logs/nemotron-sdm.log (2026-11-25 22:34): same 6.80 GiB request at 7.88 GiB allocated'],
        non_pytorch_context_gib='about 0.29 (8.40 in use - 7.88 allocated - 0.23 reserved-unallocated, OOM record)',
        device_need_estimate_gib=dict(ami=dict(low=21.7, high=22.5), alimeeting=dict(low=21.4, high=22.1), notsofar=dict(low=9.4, high=10.1),
                                      basis='allocated peak + 0.29 GiB context + 0 to 0.7 GiB allocator slack (reserved - allocated seen on NOTSOFAR-1 SC: 0.69)'),
        this_gpu=dict(name='RTX 5080 16 GB', exposed_gib=15.44, desktop_gib=0.75),
        hardware_verdict=dict(
            headless_16gb='NO for AMI SDM/MHM and AliMeeting Far/Near: even with the desktop gone (~15.44 + 0.75 = ~16.2 GiB) the need is ~21.4-22.5 GiB. NOTSOFAR-1 already runs as is.',
            gpu_24gb=('Expected YES for every condition, with a thin margin on AMI: a 24 GB card exposes about 23.5 GiB to PyTorch '
                      '(this 16 GB card exposes 15.44 of 15.92 GiB). AMI needs ~21.7-22.5 GiB, so ~1.0-1.8 GiB is left headless and '
                      '~0.3-1.0 GiB with a 0.75 GiB desktop; AliMeeting ~0.4 GiB more room. Headless and '
                      'PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True would be the safe setting. Not tested; no other machine used.'),
            larger='Any 32/40/48/80 GB GPU runs it with wide margin.')),
    alimeeting_channel=dict(
        verdict='NOT OFFICIAL: no NVIDIA source names the AliMeeting far-field channel or a beamformed/averaged signal; channel index 0 is our convention (tools/verify_alimeeting.py writes block[:,0] of Test_Ali_far/audio_dir/*.wav).',
        searched=[
            'NeMo 9b3fd80 tree + git history: only examples/speaker_tasks/diarization/README.md (v2.1 results "AliMeeting Test (far)", no input definition); no AliMeeting data-preparation code',
            'card-time NeMo snapshots 058046ec and 079e4877: same README mention only',
            'card @52a4326 (README, diarization_evaluation.md, ASR_INTEGRATION_GUIDE.md, explainability.md) and all 38 card revisions (docs/nemo-weights-history): "AliMeeting Test Far ... Meetings, far-field conditions" (unlike AMI SDM / NOTSOFAR SC, not called single-channel); model input "16 kHz, single-channel"',
            'HF discussions copies (docs/nemo-mhm-release/hf_discussions): no AliMeeting mention',
            'Nemotron paper 2611.12246v1 (docs/nemotron.pdf sha256 6359e960...): "AliMeeting [20] near and far microphones (20 recordings, 2-4 speakers)"; no channel, beamforming or averaging',
            'Streaming Sortformer paper 2507.18446v1: AliMeeting near and far used for training only; no channel statement; evaluation DIHARD III, CALLHOME Part2, CH109',
            'Sortformer paper 2409.06656: no AliMeeting',
            'nvidia/diar_streaming_sortformer_4spk-v2.1 card: AliMeeting Test near/far results, no channel statement',
            'Forced-alignment paper 2507.09226v2 (reference labels named by the card): first array channel stated only for AMI-SDM; AliMeeting far-field input not described'],
        consistency='channel-0 Track B DER vs card: 30.4 s 10.473/10.485 vs 10.47; 1.04 s 10.821/10.838 vs 10.80; 0.64 s 11.020/11.039 vs 11.03; 0.32 s 11.639/11.628 vs 11.60 (A/B) - consistent, not proof.'),
    timing_protocol=dict(
        scope='Diagnostic only (registered "nothing scored or recorded as a result"). One AMI SDM meeting (IS1009a, 839.0 s), batch 1, installation A (env/nemotron-official-cu13), official e2e_diarize_speech.py run in-process via runpy with the recipe arguments plus no_der=true; both GPU leases held (flock large-gpu.lock + dicow-second-gpu.lock).',
        instrumentation='class-level wrapper on SortformerEncLabelModel.forward_streaming_step with torch.cuda.synchronize() before/after (synchronized wall time per step); first 5 steps excluded as warm-up; wrapper on test_batch for inference wall time and torch peak memory; nvidia-smi process memory sampled every 0.2 s. No file of the official tree changed.',
        scripts=['audit/nemotron-research-path-20261130/scripts/single_stream_timing.py', 'audit/nemotron-research-path-20261130/scripts/run_timing_queue.sh'],
        log='audit/nemotron-research-path-20261130/out/gpu-timing.log'),
)
REC.write_text(json.dumps(record, indent=1, ensure_ascii=False) + '\n')
print('wrote', REC)
for lat, v in latencies.items():
    t = v['timing']
    print(lat, v['chunk_s'], v['right_context_s'], v['input_buffer_latency_s'],
          None if not t else (t['steps'], round(t['step_ms']['median'], 2), round(t['step_ms']['p99'], 2), round(t['step_rtf_median'], 4),
                              round(t['rtf_steps'], 5), round(t['rtfx_steps'], 1), round(t['memory']['peak_allocated_inference_mib']),
                              round(t['memory']['peak_reserved_inference_mib']), t['memory']['nvidia_smi_process_peak_mib'], round(t['wall_total_s'], 1)))
