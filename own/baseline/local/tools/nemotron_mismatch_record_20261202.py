"""Nemotron NEM 9.2 record (CPU): evidence/inputs/nemotron-mismatch-analysis-20261202.json from
  .artifacts/outputs/nemotron-equivalence-20261202/mismatch-margins.json (tools/nemotron_mismatch_margins_20261202.py),
  .artifacts/outputs/nemotron-lowlat-dither-20261202/seed-*/record.json (tools/nemotron_lowlat_dither_20261202.py; PROTOCOL.md
  "Registered 2026-12-02 18:54 KST: Nemotron AMI SDM 0.32 s one-LSB dither control (NEM 9.2)"),
  evidence/inputs/nemotron-paperfaithful-20261202.json (registered A/B values) and file:line references read from the pinned sources.
    python3 tools/nemotron_mismatch_record_20261202.py
"""
import hashlib
import json
from pathlib import Path
import statistics

base = Path(__file__).resolve().parents[1]
root = (base/'.artifacts').resolve()
MARG = root/'outputs/nemotron-equivalence-20261202/mismatch-margins.json'
DITHER = root/'outputs/nemotron-lowlat-dither-20261202'
NEMO = 'src/nemotron (NeMo 9b3fd80)'


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    m = json.loads(MARG.read_bytes())
    pf = {f"{c['channel']}-{c['latency']}": c for c in json.loads((base/'evidence/inputs/nemotron-paperfaithful-20261202.json').read_bytes())['conditions']}
    margins = {}
    for k, c in m['conditions'].items():
        s = c['stats']
        margins[k] = dict(
            our_count_equals_card_scorer_log={e: s[e]['our_SCA_equals_logged'] for e in s},
            count_from_posteriors_equals_rttm={e: f"{s[e]['count_from_posteriors_equals_rttm']}/{s[e]['recordings']}" for e in s},
            percent_speaker_frames_within_1_bf16_step_of_0_5={e: round(100 * s[e]['fraction_frames_within_1_bf16_step'], 4) for e in s},
            percent_speaker_frame_decisions_differing_A_vs_B=round(100 * c['A_vs_B']['frame_decisions']['fraction'], 4) if c['A_vs_B'] else None,
            recordings_whose_count_differs_A_vs_B=c['A_vs_B'].get('recordings_count_differs_A_B'),
            count_margin_steps_of_those_recordings_A_B=c['A_vs_B'].get('margins_of_changed_A_B_steps'),
            miscounted_in_A_ref_hyp_margin_steps={u: [v['ref'], v['hyp'], v['margin_steps']] for u, v in c['miscounted'].get('A', {}).items()},
            paper=pf[k]['paper'], A=pf[k]['A']['metrics'], B=pf[k]['B']['metrics'])
    seeds = []
    for d in sorted(DITHER.glob('seed-*')):
        if (d/'record.json').is_file():
            r = json.loads((d/'record.json').read_bytes())
            seeds.append(dict(seed=r['seed'], exit_code=r['monitor']['exit_code'], wall_s=r['monitor']['wall_s'], gpu_used_max_mib=r['monitor']['gpu_used_max_mib'],
                              score=r.get('score'), changed_sample_fraction=sum(v['changed_samples'] for v in r['inputs'].values()) / sum(v['samples'] for v in r['inputs'].values())))
    ders = [s['score']['DER_percent'] for s in seeds if s.get('score')]
    dither = dict(registered='PROTOCOL.md "Registered 2026-12-02 18:54 KST: Nemotron AMI SDM 0.32 s one-LSB dither control (NEM 9.2)"',
                  tool_sha256=sha(base/'tools/nemotron_lowlat_dither_20261202.py'), seeds=seeds,
                  unperturbed_A=pf['sdm-0.32']['A']['metrics'], unperturbed_B=pf['sdm-0.32']['B']['metrics'], card=pf['sdm-0.32']['paper'])
    if len(ders) >= 2:
        sd = statistics.stdev(ders)
        dither.update(DER_min=min(ders), DER_max=max(ders), DER_mean=statistics.mean(ders), DER_sd=sd,
                      card_inside_range=min(ders) <= 12.95 <= max(ders),
                      verdict=('sensitivity hypothesis SUPPORTED (sd >= 0.15 pp and range contains 12.95)' if sd >= 0.15 and min(ders) <= 12.95 <= max(ders)
                               else 'sensitivity hypothesis REJECTED (sd < 0.05 pp and 12.95 outside the range)' if sd < 0.05 and not (min(ders) <= 12.95 <= max(ders))
                               else 'INCONCLUSIVE under the registered rule'))
    record = dict(
        title='Nemotron mismatching conditions: CPU analysis of existing outputs and one registered GPU control (NEM 9.2)',
        directive='user directive 2026-12-02 18:49 (priority 7): 24 condition results kept, not re-run',
        speaker_count_definition=dict(
            card_scorer=[f'{NEMO} nemo/collections/asr/metrics/der.py:221-241 (_count_speakers_in_manifest_region: speakers with a segment overlapping '
                         '[offset, offset+duration], no minimum duration)', f'{NEMO} der.py:588-601 (correct when ref == hyp; MAE = sum |ref-hyp| / N)',
                         f'{NEMO} der.py:640,656 (Spk. Count Acc. printed by the script)'],
            hypothesis_side=[f'{NEMO} examples/speaker_tasks/diarization/neural_diarizer/e2e_diarize_speech.py:101 (bypass_postprocessing=True)',
                             f'{NEMO} nemo/collections/asr/parts/utils/vad_utils.py:2139-2146 (onset = offset = 0.5, no pad, no min duration)'],
            ours='recipes/nemo_score.py calls the same function on the same annotations',
            matches=('yes: in all 12 mismatching conditions our SCA equals the script\'s own logged Spk. Count Acc. for A and B, and the count rebuilt '
                     'from the stored posteriors (a speaker is present when any 10 ms frame has p > 0.5) equals the RTTM count on every recording')),
        streaming_settings=dict(
            card=['models/nemotron/README.md:153-156 (spkcache 264; fifo 40/264/264/264; chunk 340/9/6/3; right context 40/4/2/1; update 300/222/222/222)',
                  'models/nemotron/README.md:192-205 (evaluation command)'],
            ours='recipes/nemotron.py:57 and every stored command.json / predictions metadata: identical values; async_streaming False (e2e_diarize_speech.py:118 default, card does not set it); chunk_left_context=0 explicit (default None, registered 2026-11-28 as equal)',
            matches=True),
        input_channel=dict(
            ami_sdm=f'Array1-01 ({NEMO} scripts/dataset_processing/speaker_tasks/get_ami_data.py:30); PCM equal to the Edinburgh release (evidence/inputs/nemo-ami-sdm-headset-events.json)',
            alimeeting_far=f'8-channel array file; the official lhotse loader keeps channel 0 only ({NEMO} nemo/collections/asr/data/audio_to_diar_label_lhotse.py:63,75; e2e_diarize_speech.py:106 use_lhotse=True); the card does not name a channel',
            notsofar_sc='the 160 official sc_*/ch0.wav single-channel devices (models/nemotron/README.md:486)'),
        headset_mix_definition=dict(
            card='models/nemotron/README.md:481 (AliMeeting Test Near), :485 (NOTSOFAR1 Eval MHM): "Meetings, mix of headset microphones"; no recipe, gain or channel rule',
            ami_mhm=f'documented: AMI\'s own released Mix-Headset WAV ({NEMO} scripts/dataset_processing/speaker_tasks/get_ami_data.py:30)',
            notsofar=('no mix in the official CHiME-8 data prep: src/chime-utils/chime_utils/dgen/notsofar1.py:181-199 links each close-talk (lapel) WAV as a '
                      'separate per-speaker device'),
            alimeeting=('no mixing script in NeMo (grep of scripts/examples/nemo: only a README mention); the pinned lhotse AliMeeting recipe keeps each '
                        'headset WAV as its own per-speaker recording, no mix (src/lhotse-butf/lhotse/recipes/ali_meeting.py:136-139,151-173)'),
            consequence=('AliMeeting Near and NOTSOFAR-1 MHM inputs are local constructions (equal-weight mean; NOTSOFAR-1 pairs of sessions map to one '
                         'waveform), so their speaker-count gaps cannot be attributed to the model or the stack')),
        scorer_and_reference=dict(
            scorer='recipes/nemo_score.py: NeMo score_labels, collar 0, ignore_overlap false (card command collar=0 ignore_overlap=false), whole recording as UEM',
            reference='forced-alignment RTTMs linked by the card (nttcslab-sp/diar-forced-alignment; models/nemotron/README.md:481-486), local copies src/forced/...',
            matches='scores equal the official script\'s logged values (above); reference files are the card-linked forced alignments'),
        floating_point_sensitivity=dict(definition=m['definition'], bf16_step=m['bf16_step_at_0_5'], per_condition=margins,
                                        summary=('Only 0.02-0.06 % of speaker-frames lie within one bf16 step of the 0.5 threshold, but A and B disagree on '
                                                 '0.04-0.95 % of speaker-frame decisions: the stacks diverge through the streaming state (speaker cache / FIFO), '
                                                 'not only by threshold rounding. AMI SDM low latency: no count changes between stacks (miscounted EN2002c, '
                                                 'ES2004b have extra-track margins >= 106 steps), DER moves through 0.47-0.95 % frame decisions. AliMeeting Far '
                                                 '0.64 B: the one flipped recording (R8008_M8014) has a count margin of 7 (A) / 19 (B) steps. AliMeeting Near '
                                                 '30.4: the miscount (R8009_M8028, 2 -> 3) has a 97-step margin in every stack (not FP). NOTSOFAR-1 MHM flips '
                                                 'occur in identical session pairs at 1.5-29 steps.')),
        dither_control=dither,
        second_experiment='none run (registration 18:54: the MHM / AliMeeting Near gaps depend on an undocumented mix; testing a chosen mix would be tuning)',
        open_items=['patch equivalence for the first card sub-batches AMI [0,12) and AliMeeting [0,17) (needs >= 22 GiB GPU; not available)',
                    'authors\' headset mixes for AliMeeting Near and NOTSOFAR-1 MHM (unpublished)', 'GPU architecture effect (one GPU here)'],
        sources=dict(margins=str(MARG.relative_to(root.parent)), margins_sha256=sha(MARG), margins_tool_sha256=sha(base/'tools/nemotron_mismatch_margins_20261202.py'),
                     record_tool_sha256=sha(__file__)))
    target = base/'evidence/inputs/nemotron-mismatch-analysis-20261202.json'
    target.write_text(json.dumps(record, indent=1) + '\n')
    print(target, sha(target))
    print(json.dumps({k: v for k, v in dither.items() if k != 'seeds'}, indent=1))
    for s in seeds:
        print(s['seed'], s['exit_code'], s['wall_s'], (s['score'] or {}).get('DER_percent'), (s['score'] or {}).get('SCA_percent'))


if __name__ == '__main__':
    main()
