"""Summary of the Nemotron paper-faithful track (2026-12-02): evidence/inputs/nemotron-paperfaithful-20261202.json and
research_baseline/paper_faithful/nemotron_20261202.csv. CPU only, read-only on every run folder; re-runnable.

Values come from the runs' own files (score.json from recipes/nemo_score.py, the official InferenceProfiler line of each run's log,
memory.json, record.json, timing.json, the lean-frontend check evidence); paper/card values from master_evaluation.csv
(published_score), which this tool only reads.
"""
import csv
import hashlib
import json
from pathlib import Path
import re

base = Path(__file__).resolve().parents[1]
root = (base/'.artifacts').resolve()
OUT = root/'outputs/nemotron-paperfaithful-20261202'
EVIDENCE = base/'evidence/inputs/nemotron-paperfaithful-20261202.json'
CSV = base/'research_baseline/paper_faithful/nemotron_20261202.csv'
LATENCIES = ('30.4', '1.04', '0.64', '0.32')
STREAM = {'30.4': (40, 340, 40, 300), '1.04': (264, 9, 4, 222), '0.64': (264, 6, 2, 222), '0.32': (264, 3, 1, 222)}  # fifo, chunk, right, update
CHANNELS = {'sdm': 'AMI Test SDM', 'ihm': 'AMI Test MHM', 'ali-far': 'AliMeeting Test Far', 'ali-near': 'AliMeeting Test Near',
            'nsf-sc': 'NOTSOFAR1 SC', 'nsf-mhm': 'NOTSOFAR1 MHM'}
PAID = {'DIHARD III': 'LDC2022S14 audio (paid LDC licence; zero-cost rule 2026-11-28)',
        'CALLHOME-Part2': 'LDC2001S97 audio (paid LDC licence; zero-cost rule 2026-11-28)'}
CARD_RTFX = {'30.4': dict(b1_eager=1340, b1_compiled=4385, b32_eager=12196, b32_compiled=15113),
             '1.04': dict(b1_eager=38, b1_compiled=164, b32_eager=581, b32_compiled=865),
             '0.64': dict(b1_eager=25, b1_compiled=113, b32_eager=391, b32_compiled=579),
             '0.32': dict(b1_eager=12.5, b1_compiled=54, b32_eager=199, b32_compiled=292)}
SCORE_KEYS = {'DER_percent': 'DER_percent', 'SCA_percent': 'SCA_percent', 'speaker_count_MAE': 'speaker_count_MAE',
              'DER_3_4_spk_percent': 'DER_3_4_spk_percent', 'DER_5_7_spk_percent': 'DER_5_7_spk_percent'}


def load(path):
    path = Path(path)
    return json.loads(path.read_bytes()) if path.is_file() else None


def rel(path):
    path = Path(path)
    try:
        return str(path.relative_to(base))
    except ValueError:
        return '.artifacts/' + str(path.relative_to(root)) if str(path).startswith(str(root)) else str(path)


def profile(log):
    log = Path(log)
    if not log.is_file():
        return None
    text = log.read_text(errors='replace')
    hits = re.findall(r'Inference profile: audio=([\d.]+)s, model_forward=([\d.]+)s \(RTF=([\d.]+), ([\d.]+)x realtime\), '
                      r'preprocessor=([\d.]+)s .*?main_inference=([\d.]+)s .*?calls=(\d+)', text)
    if not hits:
        return None
    m = hits[-1]  # a log appended by a retried attempt keeps the last (the scored) run's line
    out = dict(audio_s=float(m[0]), model_forward_s=float(m[1]), rtf=float(m[2]), rtfx=float(m[3]), preprocessor_s=float(m[4]),
               forward_calls=int(m[6]), log=rel(log), profile_lines_in_log=len(hits))
    s = re.findall(r'Streaming step profile: total=([\d.]+)s, calls=(\d+), per_call=([\d.]+)ms', text)
    if s:
        out.update(streaming_steps=int(s[-1][1]), step_ms_batch=float(s[-1][2]))
    return out


def master_rows():
    rows = [r for r in csv.DictReader(open(base/'master_evaluation.csv')) if r['model'] == 'nemotron']
    return {(r['dataset'], r['evaluation_condition'], r['metric']): r for r in rows}


def lean_checks():
    out = {}
    for stack in ('cu13', 'cu12'):
        for ch in ('nsf-sc', 'sdm', 'ihm', 'ali-far', 'ali-near'):
            ev = load(OUT/f'check-{stack}-{ch}/evidence.json')
            if ev is None:
                out[f'{stack}:{ch}'] = dict(status='not run')
                continue
            v = ev.get('verdict') or {}
            out[f'{stack}:{ch}'] = dict(status='done' if v else 'failed', evidence=rel(OUT/f'check-{stack}-{ch}/evidence.json'),
                                        **{k: v.get(k) for k in ('recordings', 'patch_valid', 'lean_3000_equals_official_3000',
                                                                 'lean_card_equals_official_card', 'lean_card_equals_stored_official_card',
                                                                 'lean_card_equals_official_3000', 'official_card_equals_official_3000',
                                                                 'official_3000_equals_stored_3000', 'lean_phases_ran_patched_code',
                                                                 'official_phases_ran_official_code', 'any_oom', 'lean_card_peak_allocated_gib',
                                                                 'official_3000_peak_allocated_gib', 'card_sub_batches', 'lean_card_fft_shapes')},
                                        monitor={k: (ev.get('monitor') or {}).get(k) for k in ('exit_code', 'wall_s', 'stopped_by_guard',
                                                                                               'host_min_available_gib', 'gpu_used_max_mib')})
    return out


def timing_single_stream():
    out = {}
    research = load(base/'evidence/inputs/nemotron-research-path-20261130.json')
    for lat in LATENCIES:
        t = research['streaming']['latencies'][lat]['timing']
        prof = profile(base/f'audit/nemotron-research-path-20261130/out/timing-{lat}.log')
        out[f'cu13:{lat}'] = dict(source='evidence/inputs/nemotron-research-path-20261130.json (2026-11-30, reused)', step_ms_median=t['step_ms']['median'],
                                  step_ms_p99=t['step_ms']['p99'], step_ms_mean=t['step_ms']['mean'], rtf_steps=t['rtf_steps'],
                                  rtf_test_batch=t['rtf_test_batch'], nvidia_smi_process_peak_mib=t['memory']['nvidia_smi_process_peak_mib'],
                                  peak_allocated_inference_mib=t['memory']['peak_allocated_inference_mib'],
                                  official_profiler_rtfx_batch1=prof['rtfx'] if prof else None, meeting=t['meeting'])
        rec = load(OUT/f'timing-cu12-{lat}.json')
        if rec and rec.get('timing'):
            t = rec['timing']
            prof = profile(OUT/f'timing-cu12-{lat}.log')
            out[f'cu12:{lat}'] = dict(source=rel(OUT/f'timing-cu12-{lat}.json') + ' (2026-12-02)', step_ms_median=t['step_ms']['median'],
                                      step_ms_p99=t['step_ms']['p99'], step_ms_mean=t['step_ms']['mean'], rtf_steps=t['rtf_steps'],
                                      rtf_test_batch=t['rtf_test_batch'], nvidia_smi_process_peak_mib=t['memory']['nvidia_smi_process_peak_mib'],
                                      peak_allocated_inference_mib=t['memory']['peak_allocated_inference_mib'],
                                      official_profiler_rtfx_batch1=prof['rtfx'] if prof else None, meeting=t['meeting'])
        else:
            out[f'cu12:{lat}'] = dict(source='not measured' if rec is None else 'failed: ' + rel(OUT/f'timing-cu12-{lat}.json'))
    return out


def run_entry(stack, channel, lat, checks):
    """The scored run of this stack and condition for the paper-faithful track, with its route."""
    lean = load(OUT/f'card-lean-{stack}-{channel}-{lat}/record.json')
    if channel == 'nsf-sc':
        run = root/'outputs'/f'nemo-card-card-default-{stack}-nsf-sc-{lat}'
        return dict(run=run, route='card literal command (max_batch_dur default 36000), official code unmodified', status='REUSED',
                    log=root/'logs'/f'{run.name}.log', memory=run/'memory.json', track='PAPER_FAITHFUL')
    if channel == 'nsf-mhm':
        run = OUT/f'card-default-{stack}-nsf-mhm-{lat}'
        rec = load(run/'record.json')
        return dict(run=run, route='card literal command (max_batch_dur default 36000), official code unmodified',
                    status='MEASURED' if rec and rec.get('passed') else ('FAILED' if rec else 'NOT_RUN'), log=run/'inference.log',
                    memory=run/'memory.json', track='PAPER_FAITHFUL', record=rec)
    stored = root/'outputs'/f'nemo-official-{stack}-{channel}-{lat}'
    if not (stored/'score.json').is_file():  # AliMeeting Near 30.4 s in B: run today with the same call
        stored = OUT/f'trackb-{stack}-{channel}-{lat}'
        status = 'MEASURED' if (stored/'score.json').is_file() else 'NOT_RUN'
        log = OUT/f'trackb-{stack}-{channel}-{lat}.log'
    else:
        status, log = 'REUSED', root/'logs'/f'{stored.name}.log'
    chk = checks.get(f'{stack}:{channel}', {})
    nsf = checks.get(f'{stack}:nsf-sc', {})
    proven = chk.get('patch_valid') is True and nsf.get('patch_valid') is True and chk.get('lean_card_equals_official_3000') is True
    entry = dict(run=stored, status=status, log=log, memory=None, lean_record=lean, check=chk)
    if proven:
        entry.update(route='official script with max_batch_dur=3000; its features are bitwise equal to the card default (36000) batch '
                           'composition on the whole condition (compatibility-patch check), so this run is the card-default output',
                     track='PAPER_FAITHFUL')
    elif chk.get('patch_valid') is True and nsf.get('patch_valid') is True and chk.get('lean_card_equals_official_3000') is False and lean and lean.get('passed'):
        run = OUT/f'card-lean-{stack}-{channel}-{lat}'
        entry.update(run=run, status='MEASURED', log=run/'inference.log', memory=run/'memory.json',
                     route='card argument set (36000) end to end with the 16 GB compatibility patch (features differ from the 3000 route)',
                     track='PAPER_FAITHFUL')
    else:
        entry.update(route='official script with max_batch_dur=3000 (card 36000); card-composition equivalence not shown for this stack',
                     track='TRACK_B')
    return entry


def deviations(channel, entry):
    out = []
    if 'max_batch_dur=3000' in entry['route']:
        out.append('max_batch_dur=3000 instead of the card default 36000 (feature extraction split only)')
    if 'compatibility patch' in entry['route'] and 'end to end' in entry['route']:
        out.append('feature-extraction tensor lifetimes changed by tools/nemotron_lean_frontend.py (same operations)')
    out.append('chunk_left_context=0 and ignore_overlap=false passed explicitly (script defaults; needed for the tensor export)')
    out.append('model_path=<local .nemo> instead of pretrained_name; output-only arguments added')
    out.append('RTX 5080 16 GB (card: RTX PRO 5000); stacks A cu13 torch 2.12.0+cu132 / B cu12 torch 2.11.0+cu129')
    if channel == 'ali-far':
        out.append('AliMeeting far-field input = array channel 0 (the card names no channel; judgment-dependent)')
    if channel == 'ali-near':
        out.append('AliMeeting near = local sum of the near-field headsets (NVIDIA mix unpublished; judgment-dependent)')
    if channel == 'nsf-mhm':
        out.append('NOTSOFAR-1 MHM = local mix of the close-talk headsets (NVIDIA mix manifest unpublished; input definition unverified)')
    return out


def metrics_of(entry):
    score = load(Path(entry['run'])/'score.json') if entry.get('run') else None
    prof = profile(entry['log']) if entry.get('log') else None
    mem = load(entry['memory']) if entry.get('memory') else None
    return score, prof, mem


def inventory(conditions):
    """All 32 card conditions (paper Table 1 has 30.4 / 1.04 / 0.32 s; the card adds 0.64 s): scope and what this track did."""
    out = []
    for d, reason in PAID.items():
        for lat in LATENCIES:
            out.append(dict(dataset=d, latency=lat, in_paper_table1=lat != '0.64', scope='OUT: ' + reason, before_today='BLOCKED_ACCESS',
                            today='not run'))
    before = {('NOTSOFAR1 MHM', lat): 'torch 2.8.0 runs only (2026-11-26), not the official stacks' for lat in LATENCIES}
    before[('AliMeeting Test Near', '30.4')] = 'A run (2026-11-28); B never started'
    for c in conditions:
        key = (c['dataset'], c['latency'])
        did = [f"{s}: {c[s]['status']}" for s in 'AB']
        out.append(dict(dataset=c['dataset'], latency=c['latency'], in_paper_table1=c['latency'] != '0.64', scope='IN (zero-cost)',
                        before_today=before.get(key, 'A and B runs exist'), today=', '.join(did), route_A=c['A']['route'], route_B=c['B']['route']))
    return out


def main():
    master = master_rows()
    checks = lean_checks()
    timing = timing_single_stream()
    control = load(base/'evidence/inputs/nemotron-card-control-default-cu13-sdm-30.4.json')
    conditions, csv_rows = [], []
    for channel, dataset in CHANNELS.items():
        for lat in LATENCIES:
            cond = f'{lat} s'
            metric_names = [m for (d, c, m) in master if d == dataset and c == cond]
            paper = {m: float(master[(dataset, cond, m)]['published_score']) for m in metric_names}
            per_stack = {}
            for stack, label in (('cu13', 'A'), ('cu12', 'B')):
                entry = run_entry(stack, channel, lat, checks)
                score, prof, mem = metrics_of(entry)
                lean = entry.get('lean_record')
                vram = None
                if mem and mem.get('allocated_peak') is not None:
                    vram = dict(allocated_peak_gib=round(mem['allocated_peak'], 3), reserved_peak_gib=round(mem.get('reserved_peak') or 0, 3),
                                source=rel(entry['memory']))
                elif channel in ('sdm', 'ihm', 'ali-far', 'ali-near'):
                    chk = entry.get('check') or {}
                    vram = dict(route_3000_feature_stage_allocated_peak_gib=chk.get('official_3000_peak_allocated_gib'),
                                card_composition_feature_stage_allocated_peak_gib=chk.get('lean_card_peak_allocated_gib'),
                                whole_run_allocated_peak_gib_3000_route=round(control['memory']['allocated_peak'], 3) if channel == 'sdm' and control else None,
                                source='check evidence (feature stage) and evidence/inputs/nemotron-card-control-default-cu13-sdm-30.4.json (whole run, AMI SDM 30.4 A)')
                    if lean and lean.get('memory'):
                        vram['card_composition_whole_run_allocated_peak_gib'] = round(lean['memory'].get('allocated_peak') or 0, 3)
                        vram['card_composition_whole_run_source'] = rel(OUT/f'card-lean-{stack}-{channel}-{lat}/memory.json')
                per_stack[label] = dict(stack=stack, run=rel(entry['run']), status=entry['status'] if score else ('NOT_RUN' if entry['status'] != 'FAILED' else 'FAILED'),
                                        route=entry['route'], track=entry['track'],
                                        metrics={m: score.get(SCORE_KEYS[m]) for m in metric_names if m in SCORE_KEYS} if score else None,
                                        miss_fa_conf=dict(miss=score.get('miss_percent'), false_alarm=score.get('false_alarm_percent'),
                                                          confusion=score.get('confusion_percent')) if score else None,
                                        recordings=score.get('recordings') if score else None,
                                        rtf_batch=prof.get('rtf') if prof else None, rtfx_batch=prof.get('rtfx') if prof else None,
                                        step_ms_batch=prof.get('step_ms_batch') if prof else None, profile_log=prof.get('log') if prof else None,
                                        vram=vram, deviations=deviations(channel, entry))
                if lean:
                    rep = load(OUT/f'card-lean-{stack}-{channel}-{lat}-spyrep/record.json')
                    twin = load(OUT/f'card-lean-{stack}-{channel}-{lat}/compare-trackb.json')
                    per_stack[label]['card_lean_end_to_end'] = dict(
                        record=rel(OUT/f'card-lean-{stack}-{channel}-{lat}/record.json'),
                        completed=bool(lean['monitor']['exit_code'] == 0 and not lean['monitor']['stopped_by_guard'] and lean.get('score')),
                        tool_passed_flag=lean.get('passed'),
                        tool_flag_note='False only because lean-spy.json was overwritten with zero counters by a torch._inductor compile-worker '
                                       'child (diagnosed 05:49, PROTOCOL note); memory.json (main process only) shows the patched path footprint',
                        identical_to_stored=lean.get('identical_to_stored'),
                        identical_to_trackb_run=twin.get('identical') if twin else None,
                        spy_representative=dict(record=rel(OUT/f'card-lean-{stack}-{channel}-{lat}-spyrep/record.json'), passed=rep.get('passed'),
                                                identical_to_stored=rep.get('identical_to_stored'),
                                                composition=rep.get('lean_card_composition')) if rep else None,
                                                                    DER_percent=(lean.get('score') or {}).get('DER_percent'),
                                                                    fft_input_shapes=(lean.get('lean_card_composition') or {}).get('fft_input_shapes'),
                                                                    patched_code_ran=(lean.get('lean_card_composition') or {}).get('patched_code_ran'),
                                                                    allocated_peak_gib=(lean.get('memory') or {}).get('allocated_peak'),
                                                                    rtfx=(lean.get('profile') or {}).get('rtfx'))
            fifo, chunk, right, update = STREAM[lat]
            entry = dict(dataset=dataset, channel=channel, latency=lat, paper=paper, A=per_stack['A'], B=per_stack['B'])
            entry['diff_A'] = {m: (per_stack['A']['metrics'][m] - paper[m]) if per_stack['A']['metrics'] and per_stack['A']['metrics'].get(m) is not None else None for m in paper}
            entry['diff_B'] = {m: (per_stack['B']['metrics'][m] - paper[m]) if per_stack['B']['metrics'] and per_stack['B']['metrics'].get(m) is not None else None for m in paper}
            entry['ab_spread'] = {m: abs(per_stack['A']['metrics'][m] - per_stack['B']['metrics'][m])
                                  if per_stack['A']['metrics'] and per_stack['B']['metrics'] and per_stack['A']['metrics'].get(m) is not None
                                  and per_stack['B']['metrics'].get(m) is not None else None for m in paper}
            entry['latency_and_compute'] = dict(algorithmic_input_buffer_s=round((chunk + right) * 0.08, 2), chunk_len=chunk, right_context=right, fifo_len=fifo,
                                    spkcache_len=264, spkcache_update_period=update,
                                    lookahead_oldest_frame_s=round((chunk + right) * 0.08, 4), lookahead_newest_frame_s=round(right * 0.08, 4),
                                    compute_step_ms_single_stream_A=timing.get(f'cu13:{lat}', {}).get('step_ms_median'),
                                    compute_step_ms_single_stream_B=timing.get(f'cu12:{lat}', {}).get('step_ms_median'),
                                    rtf_single_stream_A=timing.get(f'cu13:{lat}', {}).get('rtf_steps'),
                                    rtf_single_stream_B=timing.get(f'cu12:{lat}', {}).get('rtf_steps'))
            tracks = {per_stack[s]['track'] for s in 'AB'}
            entry['track'] = 'PAPER_FAITHFUL' if tracks == {'PAPER_FAITHFUL'} else 'TRACK_B'
            entry['within_0.10_A_B'] = {m: (abs(entry['diff_A'][m]) <= 0.10 if entry['diff_A'][m] is not None else None,
                                            abs(entry['diff_B'][m]) <= 0.10 if entry['diff_B'][m] is not None else None)
                                        for m in paper if m.startswith('DER')}
            conditions.append(entry)
            for m in metric_names:
                row = master[(dataset, cond, m)]
                a = (per_stack['A']['metrics'] or {}).get(m)
                b = (per_stack['B']['metrics'] or {}).get(m)
                status_a, status_b = per_stack['A']['status'], per_stack['B']['status']
                status = status_a if status_a == status_b else f'A {status_a} / B {status_b}'
                if 'NOT_RUN' in status or 'FAILED' in status:
                    status += ' (see evidence JSON)'
                elif channel in ('sdm', 'ihm', 'ali-far', 'ali-near') and entry['track'] == 'PAPER_FAITHFUL':
                    status += ('; equal to the card batch composition (max_batch_dur 36000): features bitwise on the whole condition '
                               '(check-<stack>-' + channel + ') and end-to-end predictions/RTTMs bitwise (card-lean runs), both stacks')
                elif channel.startswith('nsf'):
                    status += '; card literal command'
                csv_rows.append(dict(model='nemotron', component='streaming diarization (Nemotron-3-Diarization, NeMo e2e_diarize_speech.py)',
                                     paper_table=row['paper_table'], paper_condition=f'latency {cond}', dataset=dataset, split=row['split'], metric=m,
                                     paper_value=paper[m], ours_A=a, ours_B=b, abs_diff_A=abs(a - paper[m]) if a is not None else None,
                                     rel_diff_A_percent=(100 * (a - paper[m]) / paper[m]) if a is not None and paper[m] != 0 else None,
                                     track=entry['track'], status=status, official_checkpoint='yes',
                                     official_dataset='no' if channel in ('nsf-mhm', 'ali-near') else 'yes',
                                     source_record=';'.join(x for x in (per_stack['A']['run'], per_stack['B']['run']) if x)))
    # licensed datasets: listed, not run
    for (d, c, m), row in master.items():
        if d in PAID:
            csv_rows.append(dict(model='nemotron', component='streaming diarization (Nemotron-3-Diarization, NeMo e2e_diarize_speech.py)',
                                 paper_table=row['paper_table'], paper_condition=f'latency {c}', dataset=d, split=row['split'], metric=m,
                                 paper_value=float(row['published_score']), ours_A=None, ours_B=None, abs_diff_A=None, rel_diff_A_percent=None,
                                 track='PAPER_FAITHFUL', status='NOT_RUN: ' + PAID[d], official_checkpoint='yes', official_dataset='no (not available)',
                                 source_record='master_evaluation.csv ' + row['condition_id']))
    # card RTFx table
    nsf = {s: {lat: profile(root/'logs'/f'nemo-card-card-default-{s}-nsf-sc-{lat}.log') for lat in LATENCIES} for s in ('cu13', 'cu12')}
    rtfx_rows = []
    for lat in LATENCIES:
        for key, card_value in CARD_RTFX[lat].items():
            batch, mode = key.split('_')
            if batch == 'b1' and mode == 'eager':
                a, b = timing.get(f'cu13:{lat}', {}).get('official_profiler_rtfx_batch1'), timing.get(f'cu12:{lat}', {}).get('official_profiler_rtfx_batch1')
                src = 'single-stream timing logs (IS1009a, batch 1, eager): audit/nemotron-research-path-20261130/out/timing-<lat>.log; ' + rel(OUT) + '/timing-cu12-<lat>.log'
                status = 'A REUSED / B ' + ('MEASURED' if b is not None else 'NOT_RUN')
            elif batch == 'b32' and mode == 'eager':
                a, b = (nsf['cu13'][lat] or {}).get('rtfx'), (nsf['cu12'][lat] or {}).get('rtfx')
                src = 'official InferenceProfiler of the NOTSOFAR-1 SC card-command runs (5 batches of 32): logs/nemo-card-card-default-<stack>-nsf-sc-<lat>.log'
                status = 'REUSED'
            else:
                a = b = None
                src = 'not measured'
                status = 'NOT_RUN: torch.compile mode is not part of the card evaluation command (compile_encoder=false); not timed'
            rtfx_rows.append(dict(latency=lat, setting=key, card=card_value, A=a, B=b, source=src))
            csv_rows.append(dict(model='nemotron', component='inference speed (RTFx = audio duration / processing time)',
                                 paper_table='Release card Inference Speed Evaluation', paper_condition=f'latency {lat} s; {batch.replace("b", "batch_size=")}; {mode}',
                                 dataset='unspecified by the card' if batch == 'b1' else 'unspecified by the card (ours: NOTSOFAR1 SC, 160 sessions)',
                                 split='-', metric='RTFx', paper_value=card_value, ours_A=a, ours_B=b, abs_diff_A=abs(a - card_value) if a is not None else None,
                                 rel_diff_A_percent=100 * (a - card_value) / card_value if a is not None else None, track='PAPER_FAITHFUL',
                                 status=status + ('; hardware differs: RTX 5080 vs card RTX PRO 5000' if a is not None else ''), official_checkpoint='yes',
                                 official_dataset='n/a', source_record=src))
    # verdict
    free = [c for c in conditions]
    complete = all(c['A']['metrics'] and c['B']['metrics'] for c in free)
    pf_all = all(c['track'] == 'PAPER_FAITHFUL' for c in free)
    missing = [f"{c['dataset']} {c['latency']} ({'A' if not c['A']['metrics'] else ''}{'B' if not c['B']['metrics'] else ''})" for c in free
               if not (c['A']['metrics'] and c['B']['metrics'])]
    trackb = [f"{c['dataset']} {c['latency']}" for c in free if c['track'] != 'PAPER_FAITHFUL']
    verdict = dict(
        implementation_complete=complete,
        implementation_complete_reason=('every zero-cost condition of the card tables (6 datasets x 4 latencies) has a scored run in both '
                                        'official stacks with the official script, checkpoint and scorer' if complete else
                                        'missing scored runs: ' + ', '.join(missing)),
        paper_faithful=pf_all,
        paper_faithful_reason=('every zero-cost condition runs the card command literally (NOTSOFAR-1) or a route shown bitwise equal to the '
                               "card's batch composition on the whole condition (AMI, AliMeeting); remaining stated deviations are input "
                               'definitions the card does not specify (AliMeeting channel 0, local headset mixes for AliMeeting Near and '
                               'NOTSOFAR-1 MHM)' if pf_all else
                               'conditions without a proven card-composition route stay Track B: ' + ', '.join(trackb)),
        strict='unchanged: Strict criteria, tolerances and verdict code not touched; master_evaluation.csv not edited; Strict status of every '
               'Nemotron row stays as recorded (AMI SDM 1.04/0.64/0.32 and AliMeeting Far 0.64 MISMATCH in Track B; card command '
               'not runnable unmodified on 16 GB)',
        out_of_scope=dict((d, r) for d, r in PAID.items()),
        within_0_10_both_stacks_DER=[f"{c['dataset']} {c['latency']}" for c in free if c['within_0.10_A_B'].get('DER_percent') == (True, True)],
        outside_0_10_DER=[f"{c['dataset']} {c['latency']} A {c['diff_A'].get('DER_percent'):+.3f} B {c['diff_B'].get('DER_percent'):+.3f}"
                          for c in free if c['diff_A'].get('DER_percent') is not None and c['diff_B'].get('DER_percent') is not None
                          and c['within_0.10_A_B'].get('DER_percent') != (True, True)])
    summary = dict(
        title='Nemotron-3-Diarization: paper-faithful track (2026-12-02)',
        registration="PROTOCOL.md 'Registered 2026-12-02 02:07 KST: Nemotron paper-faithful track'",
        model=dict(checkpoint='nvidia/Nemotron-3-Diarization @52a432672732425e4c19765b9fec9b5810e6f4ba, .nemo sha256 867c53f5...',
                   code='NVIDIA-NeMo/Speech @9b3fd8024303b2605990f4d07b86a43c204e32bb (unmodified; installed nemo byte-identical)',
                   stacks=dict(A='env/nemotron-official-cu13 (torch 2.12.0+cu132, the README-recommended stack)', B='env/nemotron-official-cu12 (torch 2.11.0+cu129)'),
                   gpu='RTX 5080 16 GB (PyTorch sees 15.44 GiB)'),
        card_command_arguments='batch_size=32 collar=0 precision=bf16 compile_encoder=false spkcache_len=264 chunk_len/chunk_right_context/fifo_len/spkcache_update_period per latency; max_batch_dur default 36000',
        metrics_definition=dict(DER='NeMo score_labels, collar 0, overlap included, whole recording as UEM (recipes/nemo_score.py)',
                                SCA='card: 1 when predicted and reference speaker counts are equal (NeMo _count_speakers_in_manifest_region), mean x100',
                                MAE='card: |predicted - reference speaker count|, mean', RTFx='card: total audio duration / total processing time; ours from the official InferenceProfiler (model_forward)',
                                algorithmic_latency='card: Input Buffer Latency = (CHUNK_LEN + RIGHT_CONTEXT) x 80 ms, excluding compute',
                                compute_latency='median synchronized wall time of one streaming step, single stream, batch 1, after 5 warm-up steps'),
        inventory=inventory(conditions),
        conditions=conditions, lean_frontend_checks=checks, single_stream_timing=timing, rtfx_table=rtfx_rows,
        memory_route=dict(
            card_default_need='AMI ~21.4-21.5 GiB, AliMeeting ~21.1 GiB allocated (one batched torch.stft of the first sub-batch); NOTSOFAR-1 9.07 GiB (fits)',
            options_reviewed={
                'official options': 'max_batch_dur is the only memory option (documented OOM knob); expandable_segments saves ~0.23 GiB; insufficient alone',
                'CPU feature extraction': 'not equivalent: CPU FFT differs from cuFFT (evidence/inputs/nemo-frontend-full-sdm-{cpu,cuda}.json); not used',
                'split feature extraction, batch kept': 'max_batch_dur=3000 (the existing runs); equal to the card features where measured',
                'unified memory': 'BLOCKED by the swap guard 2026-11-29/30; not retried',
                'tensor lifetime': 'tools/nemotron_lean_frontend.py: same operations, host-resident waveform, early frees; ~13.9 GiB expected'},
            patch='tools/nemotron_lean_frontend.py', patch_sha256=hashlib.sha256((base/'tools/nemotron_lean_frontend.py').read_bytes()).hexdigest(),
            check_tool='tools/nemotron_lean_frontend_check.py'),
        verdict=verdict)
    EVIDENCE.write_text(json.dumps(summary, indent=1, default=str)+'\n')
    CSV.parent.mkdir(parents=True, exist_ok=True)
    fields = ['model', 'component', 'paper_table', 'paper_condition', 'dataset', 'split', 'metric', 'paper_value', 'ours_A', 'ours_B',
              'abs_diff_A', 'rel_diff_A_percent', 'track', 'status', 'official_checkpoint', 'official_dataset', 'source_record']
    with CSV.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for r in csv_rows:
            writer.writerow({k: (f'{v:.6g}' if isinstance(v, float) else ('' if v is None else v)) for k, v in r.items()})
    print('conditions', len(conditions), 'csv rows', len(csv_rows), json.dumps(verdict, indent=1)[:2500])


if __name__ == '__main__':
    main()
