"""Build evidence/inputs/lseend-errloc-20261202.json (directive 18:49) from .artifacts/outputs/lseend-errloc-20261202/*.json.
Run: .artifacts/env/lseend/bin/python -I recipes/lseend_errloc_20261202_record.py
"""
import hashlib
import json
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
OUT = BASE / '.artifacts/outputs/lseend-errloc-20261202'


def read(name):
    return json.loads((OUT / name).read_text())


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    fr, rf, ib, it, f0, al, hu = (read(n) for n in ('frames.json', 'refine.json', 'ib4002_heads.json', 'internals.json', 'f0.json',
                                                     'ib4002_alignment_f0.json', 'heads_used.json'))
    t, d = fr['splits']['test'], fr['splits']['dev']
    rt, rd = rf['splits']['test'], rf['splits']['dev']
    snr = {m: round(x['snr_db'], 1) for s in ('test', 'dev') for v in rf['splits'][s]['sites'].values() for m, x in v['per_meeting'].items()}
    m2, m1 = it['meetings']['IB4002'], it['meetings']['IB4001']
    rec = dict(
        model='LS-EEND', created='2026-12-02', directive='coordinator 18:49 KST (priority 8, CPU only)',
        result_unchanged=dict(eval=20.993, dev=21.451, paper=dict(eval=20.76, dev=20.97), scorer='metrics.py gen_ref 10 ms',
                              input='sox -R', max_speakers=5),
        method=dict(
            frame_attribution='recipes/lseend_errloc_20261202.py: official label rule + 100 ms decisions held over 10 frames + '
                              'pyannote Hungarian mapping; per-frame miss / FA / confusion equal to the stored metrics.py components on '
                              '%d/16 eval and %d/18 dev meetings (asserted)' % (
                                  sum(c['equal_to_metrics_py'] for c in t['per_meeting_check'].values()),
                                  sum(c['equal_to_metrics_py'] for c in d['per_meeting_check'].values())),
            internals='recipes/lseend_internals_20261202.py (registered 18:57, heading misprinted 19:12): official model class, '
                      'ami.ckpt, model.test(..., S+2); control bit-identical to the stored preds (IB4002 %s, IB4001 %s)' % (
                          m2['control']['bit_identical'], m1['control']['bit_identical'])),
        findings=[
            dict(id='L1', topic='IB4002 speaker-assignment failure',
                 evidence=[
                     'Heads (stored posteriors, 30 s windows): head 0 absorbs all four reference speakers from the first window (0-30 s: '
                     'reference 1/4/13/2 s per speaker, head 0 14 s); head 1 is active 23 s in total (mostly 30-60 s), head 2 first at '
                     '528.8 s (2.5 s total), heads 3-4 never. Same four participants in IB4001: heads open at 8.7, 50.5, 249.5, 430.1 s.',
                     'Embeddings (internals test): cosine between the speakers\' mean single-speaker embeddings is %s in IB4002 but %s in '
                     'IB4001; nearest-centroid accuracy %s vs %s. The encoder output does not separate the speakers in IB4002, so the '
                     'collapse starts before the attractor decoder.' % (
                         {k: round(v, 3) for k, v in m2['solo_mean_embedding_cosine'].items()},
                         {k: round(v, 3) for k, v in m1['solo_mean_embedding_cosine'].items()},
                         {k: round(v, 2) for k, v in m2['solo_nearest_centroid_accuracy'].items()},
                         {k: round(v, 2) for k, v in m1['solo_nearest_centroid_accuracy'].items()}),
                     'Not a block boundary: the first retention block ends at 50 s and the collapse is present in 0-30 s. Not a long-run '
                     'state drift: present from the start, mean speaker-attractor cosine 0.44 / 0.29 / 0.21 in the first three windows.',
                     'Reference/audio correspondence: 100 ms energy vs reference activity peaks at lag -1..0 in every 300 s block '
                     '(IB4001 the same), no offset or drift. Pitch: reference FIO093 (F) regions have median F0 ~116 Hz and MIO091 (M) '
                     '~195 Hz in every 300 s block; the only sex/F0 mismatches among all 34 meetings. This is the documented AMI data '
                     'problem for IB4002 ("Channel mapping for audio is wrong ... should be A->3; B->2; C->0; D->1", '
                     'https://groups.inf.ed.ac.uk/ami/corpus/dataproblems.shtml; local meetings.xml still has A->0, B->1, C->2, D->3). '
                     'It renames speakers consistently over the whole meeting; the optimal speaker mapping makes DER invariant to it.',
                     'IB4002 has the lowest Mix-Headset SNR of all 34 meetings (median single-speaker minus silence level %.1f dB; next '
                     'lowest %.1f dB; IB4001 %.1f dB).' % (snr['IB4002'], sorted(snr.values())[1], snr['IB4001'])],
                 verdict='Model failure on this recording (speaker embeddings collapse from the start, lowest SNR); the known IB4002 '
                         'channel-mapping erratum only permutes names (no DER effect). Not an implementation error. IB4002 carries '
                         '16.2 % of the dev error (DER 70.3 %).'),
            dict(id='L2', topic='Chunk boundaries and streaming state',
                 evidence=[
                     'Chunkwise retention (recurrent_chunk_size 500 = 50 s) is algebraically equal to the recurrent form here (decay 0; the '
                     'inner and cross terms share one scale that the per-head group norm removes); the frame-by-frame streaming path '
                     'changed 14 / 18 decisions over the full splits (evidence/inputs/lseend-streaming-{test,dev}.json).',
                     'DER by position inside the 50 s block (5 s bins): eval %s, dev %s; the first bin is not elevated.' % (
                         [round(b['DER'], 1) for b in t['retention_block_position']], [round(b['DER'], 1) for b in d['retention_block_position']]),
                     'After silences: first 5 s after a >= 2 s / >= 5 s / >= 10 s reference silence: eval DER %s, dev %s (elsewhere about '
                     '20-21); these 5 s windows after >= 2 s silences hold 9.0 %% of the reference speech and %.1f / %.1f %% of the error.' % (
                         [round(v['DER_after'], 1) for v in t['after_long_silence'].values()],
                         [round(v['DER_after'], 1) for v in d['after_long_silence'].values()],
                         100 * rt['after_silence_ge_2s_first_5s']['share_of_error'], 100 * rd['after_silence_ge_2s_first_5s']['share_of_error']),
                     'Time in meeting: first 100 s DER %.1f / %.1f (empty state at the start); pooled before / after 1600 s (longest '
                     'adaptation segment, tex:504) %.2f / %.2f (eval), %.2f / %.2f (dev); within the meetings longer than 2000 s %.2f / '
                     '%.2f (eval, 10) and %.2f / %.2f (dev, 7), later part worse in 7/10 and 5/7.' % (
                         t['time_bins_100s']['0']['DER'], d['time_bins_100s']['0']['DER'],
                         t['before_after_1600s']['before_1600s']['DER'], t['before_after_1600s']['after_1600s']['DER'],
                         d['before_after_1600s']['before_1600s']['DER'], d['before_after_1600s']['after_1600s']['DER'],
                         rt['long_meetings_within']['DER_before_1600s'], rt['long_meetings_within']['DER_after_1600s'],
                         rd['long_meetings_within']['DER_before_1600s'], rd['long_meetings_within']['DER_after_1600s'])],
                 verdict='No block-boundary effect. Error is raised at meeting start, after long silences (turn onsets, speaker '
                         're-identification) and somewhat beyond 1600 s; these are model properties consistent with the recipe, not '
                         'implementation errors.'),
            dict(id='L3', topic='Feature / posterior / reference alignment',
                 evidence=[
                     'Audio log energy (10 ms, centred like the official STFT) vs reference activity: best lag %d (eval) / %d (dev) x 10 ms.' % (
                         t['alignment']['best_lag_energy_10ms'], d['alignment']['best_lag_energy_10ms']),
                     'Hypothesis activity vs reference activity at 10 ms: best lag %d / %d x 10 ms, i.e. the scored hypothesis is 40-50 ms '
                     'late. Cause: decision i is trained on label T[10 i] (time 100 i ms, subsample [::10]) and metrics.py:69 holds it over '
                     '[100 i, 100 i + 100) ms. Official code; the authors\' scorer does the same, so it cannot explain the paper gap '
                     '(a centred variant has no code basis and is not used; audit/lseend-divergence D2).' % (
                         t['alignment']['best_lag_hyp_10ms'], d['alignment']['best_lag_hyp_10ms']),
                     'Look-ahead (internals test): noise at model-input frame 1500 first changes output frame %d (all earlier frames '
                     'bit-identical); an impulse at %.3f s first changes output frame %d (expected %d from the paper latency formula).' % (
                         it['look_ahead']['feature_level']['first_changed_output_frame'], it['look_ahead']['audio_level']['impulse_time_s'],
                         it['look_ahead']['audio_level']['first_changed_output_frame'],
                         it['look_ahead']['audio_level']['expected_first_changed_output_frame'])],
                 verdict='Features, labels and reference are aligned; the 40-50 ms hypothesis lag is a property of the official scorer.'),
            dict(id='L4', topic='Checkpoint behaviour vs the training recipe',
                 evidence=[
                     'Attractors: test call uses S+2 = 7 (silence 0, speakers 1..5, termination 6). Termination head never active (max '
                     'logit %.2f / %.2f in IB4002 / IB4001); silence head agrees with reference silence on %.1f / %.1f %% of frames and '
                     'with "no speaker head active" on %.1f / %.1f %%.' % (
                         m2['heads']['termination_head_max_logit'], m1['heads']['termination_head_max_logit'],
                         100 * m2['heads']['silence_head0_agreement_with_reference_silence'],
                         100 * m1['heads']['silence_head0_agreement_with_reference_silence'],
                         100 * m2['heads']['silence_head0_agreement_with_no_speaker_head_active'],
                         100 * m1['heads']['silence_head0_agreement_with_no_speaker_head_active']),
                     'Speaker counting over all 34 meetings (S=5): heads used >= reference speakers in 33; the 5th head is active only in '
                     'TS3003c (45 frames), TS3004d (14), TS3004b (1); IB4002 is the only meeting with fewer heads than speakers.',
                     'Look-ahead exactly 9 frames (L3); tensor shapes match paper Sec. IV-B (evidence/inputs/lseend-gap-20261202.json G10).'],
                 verdict='Behaves as the recipe implies (termination marker unused, extra head nearly unused, 9-frame look-ahead).'),
            dict(id='L5', topic='Where the error sits',
                 evidence=[
                     'Speakers: the top 5 of %d (eval) / %d (dev) speakers carry %.1f / %.1f %% of miss+confusion, the top 10 %.1f / %.1f %%.' % (
                         t['speaker_error_concentration']['speakers'], d['speaker_error_concentration']['speakers'],
                         100 * t['speaker_error_concentration']['share_top5'], 100 * d['speaker_error_concentration']['share_top5'],
                         100 * t['speaker_error_concentration']['share_top10'], 100 * d['speaker_error_concentration']['share_top10']),
                     'Speaker merges (speaker almost never gets its own head; its single-speaker speech is taken by another speaker\'s '
                     'head): eval IS1009b FIO087 307/341 s (into FIE088), TS3003b MTD0010ID 168/170 s (first talks at 548 s, into '
                     'MTD009PM); dev IB4002 MIO091 501/502, FIE038 312/313, MIO092 152/152 s (into FIO093), IS1008d FIE073 287/307 s '
                     '(into MIE085), IS1008b MIE085 240/245 s (first talks at 345 s, into FIE038). Mostly Idiap recordings (IS, IB), '
                     'whose Mix-Headset SNR is lowest (site medians eval IS %.1f dB vs EN/ES/TS %.1f/%.1f/%.1f; dev IB %.1f, IS %.1f vs '
                     'ES/TS %.1f/%.1f); late-entering speakers are merged.' % (
                         rt['sites']['IS']['snr_db_median'], rt['sites']['EN']['snr_db_median'], rt['sites']['ES']['snr_db_median'],
                         rt['sites']['TS']['snr_db_median'], rd['sites']['IB']['snr_db_median'], rd['sites']['IS']['snr_db_median'],
                         rd['sites']['ES']['snr_db_median'], rd['sites']['TS']['snr_db_median']),
                     '6 of the 10 eval speakers with most miss+confusion are EN2002 participants (Edinburgh non-scenario, overlap-heavy; EN site DER %.1f, the highest eval site).' % rt['sites']['EN']['DER'],
                     'Utterances: uncovered fraction by duration <0.5 s %.0f / %.0f %%, 0.5-1 s %.0f / %.0f %%, >=5 s %.0f / %.0f %% '
                     '(short backchannels in the only_words reference are mostly missed).' % (
                         t['utterance_duration_bins']['<0.5s']['uncovered_pct'], d['utterance_duration_bins']['<0.5s']['uncovered_pct'],
                         t['utterance_duration_bins']['0.5-1s']['uncovered_pct'], d['utterance_duration_bins']['0.5-1s']['uncovered_pct'],
                         t['utterance_duration_bins']['>=5s']['uncovered_pct'], d['utterance_duration_bins']['>=5s']['uncovered_pct']),
                     'False alarm: %.1f / %.1f %% falls on vocal sounds that only_words omits (word_and_vocalsounds), %.0f / %.0f %% during '
                     'reference speech (extra heads), the rest in silence.' % (
                         100 * t['false_alarm_source']['share_vocalsound_only'], 100 * d['false_alarm_source']['share_vocalsound_only'],
                         100 * t['false_alarm_source']['fa_in_other_speech_word'] / t['false_alarm_source']['fa_total'],
                         100 * d['false_alarm_source']['fa_in_other_speech_word'] / d['false_alarm_source']['fa_total'])],
                 verdict='Error is concentrated in a few speaker merges (mainly low-SNR Idiap meetings), overlap-heavy EN2002, short '
                         'utterances and turn onsets. The only documented AMI artefact involved (IB4002 channel mapping) is DER-neutral.')],
        conclusion='No official-implementation error found; no control registered for a fix; no condition re-evaluated. The '
                   'paper-faithful result stands (eval 20.993 / dev 21.451).',
        status=dict(A_strict='MISMATCH (unchanged)', B_paper_faithful='yes (unchanged)', C_implementation='COMPLETE (unchanged)'),
        files=dict(outputs=str(OUT.relative_to(BASE)), scripts=['recipes/lseend_errloc_20261202.py', 'recipes/lseend_internals_20261202.py',
                                                                 'recipes/lseend_errloc_20261202_record.py'],
                   script_sha256={p: sha(BASE / p) for p in ('recipes/lseend_errloc_20261202.py', 'recipes/lseend_internals_20261202.py')}),
        commands=['nice -n 10 taskset -c 12-15 .artifacts/env/lseend/bin/python -I -B recipes/lseend_errloc_20261202.py {frames|ib4002|refine|f0}',
                  'OMP_NUM_THREADS=1 nice -n 10 taskset -c 12-15 .artifacts/env/lseend/bin/python -I -B recipes/lseend_internals_20261202.py',
                  'inline IB4002 per-block F0 / lag check -> .artifacts/outputs/lseend-errloc-20261202/ib4002_alignment_f0.json',
                  '.artifacts/env/lseend/bin/python -I recipes/lseend_errloc_20261202_record.py'],
        resources='one process at a time on cores 12-15, nice 10; internals test peak RSS 3.5 GiB, 75 s; MemAvailable >= 28 GiB '
                  'throughout; new files about 0.3 MB; no GPU.')
    (BASE / 'evidence/inputs/lseend-errloc-20261202.json').write_text(json.dumps(rec, indent=1) + '\n')
    for f in rec['findings']:
        print(f['id'], f['verdict'])


if __name__ == '__main__':
    main()
