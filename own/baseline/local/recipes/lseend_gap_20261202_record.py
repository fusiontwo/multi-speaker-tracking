"""Build evidence/inputs/lseend-gap-20261202.json from the outputs of recipes/lseend_gap_20261202.py (LSE stream).

Run: .artifacts/env/lseend/bin/python -I recipes/lseend_gap_20261202_record.py
"""
import hashlib
import json
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
ROOT = (BASE / '.artifacts').resolve()
OUT = ROOT / 'outputs/lseend-gap-20261202'
PF = ROOT / 'outputs/lseend-paperfaithful-20261202'
GH = 'https://github.com/Audio-WestlakeU/FS-EEND/blob/adcdde1327bc731cc4e718aa009b8d78317388e5/LS-EEND/'
HIT = 'https://github.com/hitachi-speech/EEND/blob/b851eecd8d7a966487ed3e4ff934a1581a73cc9e/'
PAPER = {'test': {'raw': 20.76, 'oracle': 16.66}, 'dev': {'raw': 20.97, 'oracle': 16.74}}


def read(p):
    return json.loads(Path(p).read_text())


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def score(run):
    s = read(run / 'score.json')
    r, o = s['raw'], s['oracle_sad']
    return dict(DER=r['DER_percent'], miss=r['miss_percent'], false_alarm=r['false_alarm_percent'],
                confusion=r['confusion_percent'], oracle_sad_DER=o['DER_percent'],
                lightning_preliminary_DER_100ms_percent_reported_only=[100 * v for v in s['lightning_preliminary_DER']],
                rtf_end_to_end=s['timing']['rtf_end_to_end'], peak_rss_GiB=s['timing']['max_rss_kbytes'] / 2 ** 20)


def main():
    pcm = read(OUT / 'pcm/pcm_variants.json')
    dvs = read(OUT / 'pcm/dither_vs_sox1441.json')
    ext = read(OUT / 'extent/extent.json')
    dec = read(OUT / 'decomp/decomposition.json')
    decisions = read(OUT / 'decomp/decisions.json')
    f092 = read(OUT / 'features/features-librosa-0.9.2.json')
    f010 = read(OUT / 'features/features-librosa-0.10.2.post1.json')
    pfj = read(BASE / 'evidence/inputs/lseend-paperfaithful-20261202.json')
    runs = {}
    for split in ('test', 'dev'):
        runs[split] = dict(PF=score(PF / 'A' / f'run-{split}-S5'), D1=score(OUT / 'D1-sox1441' / f'run-{split}-S5'),
                           D2=score(OUT / 'D2-pipe-control' / f'run-{split}-S5'))
    eff = {split: dict(sox_version_D1_minus_D2=runs[split]['D1']['DER'] - runs[split]['D2']['DER'],
                       reader_D2_minus_PF=runs[split]['D2']['DER'] - runs[split]['PF']['DER'],
                       D1_minus_PF=runs[split]['D1']['DER'] - runs[split]['PF']['DER'],
                       D1_minus_paper=runs[split]['D1']['DER'] - PAPER[split]['raw'],
                       D2_minus_paper=runs[split]['D2']['DER'] - PAPER[split]['raw'],
                       oracle_sox_version_D1_minus_D2=runs[split]['D1']['oracle_sad_DER'] - runs[split]['D2']['oracle_sad_DER'],
                       oracle_reader_D2_minus_PF=runs[split]['D2']['oracle_sad_DER'] - runs[split]['PF']['oracle_sad_DER'])
           for split in ('test', 'dev')}
    feat_equal = sum(f092['meetings'][u] == f010['meetings'][u] for u in f092['meetings'])
    s = pcm['summary']
    t, d = dec['splits']['test'], dec['splits']['dev']
    ib = d['per_meeting']['IB4002']
    es = d['per_meeting']['ES2011d']

    hyps = [
        dict(id='G1', topic='SoX version / build (version-specific rate filter)',
             hypothesis='The authors converted AMI with a SoX whose rate effect differs numerically from our 14.4.2.',
             evidence=[
                 'Our binary is Ubuntu noble sox 14.4.2+git20190427-4build4; its upstream tarball sox_14.4.2+git20190427.orig.tar.bz2 '
                 'is byte-identical to the sox-14.4.2 release tarball (sha256 81a6956d4330e75b5827316e44ae381e6f1e8928003c6aa45896da9041ea149c); '
                 'the 30 Debian patches (debian 14.4.2+git20190427-5) touch DSP code only in effects_i_dsp.c (malloc->calloc, NULL check) '
                 'and fft4g.c (size guards), i.e. no numeric change.',
                 'SoX 14.4.2 built here from the release tarball (gcc 13, -O2) gives PCM identical to our files: %d/%d meetings.'
                 % (s['src-14.4.2-hitachi']['identical_meetings'], s['src-14.4.2-hitachi']['meetings']),
                 'The lineage pins no SoX version: Hitachi EEND tools/Makefile and tools/environment.yml install none (Kaldi uses the '
                 'system package); FS-EEND/LS-EEND name no tool. The only other code family a lineage-era system provides is 14.4.1 '
                 '(e.g. Ubuntu 16.04, CentOS 7); 14.4.2 rewrote rate.c (ChangeLog: "Rate now much faster").',
                 'SoX 14.4.1 (release tarball sha256 9a8c2c6fe51e608da346a157e111508a957af9e3ecf3de26781d36e9a67fa89b) with the same '
                 'Hitachi command differs in %d of %d samples (max %d LSB; mean per-meeting RMS %.2f LSB, 0.19-8.72 LSB; one '
                 'clock-seeded dither draw differs by 0.707 LSB RMS in every meeting).'
                 % (s['src-14.4.1-hitachi']['total_differing_samples'], s['src-14.4.1-hitachi']['total_samples'],
                    s['src-14.4.1-hitachi']['max_abs_diff_lsb'], s['src-14.4.1-hitachi']['mean_rms_diff_lsb'])],
             test='Registered diagnostic D1 (SoX 14.4.1 through a wav.scp pipe) against control D2 (our PCM through the same pipe '
                  'reader), S=5, both splits; decisions compared frame by frame.',
             effect_on_DER=dict(eval=eff['test']['sox_version_D1_minus_D2'], dev=eff['dev']['sox_version_D1_minus_D2'],
                                oracle_sad_eval=eff['test']['oracle_sox_version_D1_minus_D2'],
                                oracle_sad_dev=eff['dev']['oracle_sox_version_D1_minus_D2'],
                                changed_decisions=dict(eval=decisions['splits']['test']['D1_vs_D2']['changed_decisions'],
                                                       dev=decisions['splits']['dev']['D1_vs_D2']['changed_decisions'])),
             officially_grounded=False,
             verdict='NOT AN OFFICIAL ERROR. Every 14.4.2-family build (release, Debian/Ubuntu git20190427, ours) gives the same PCM; '
                     'no official source names 14.4.1, so it is an unknowable alternative, reported as an uncertainty, not a fix. '
                     'Measured: 14.4.1 moves eval by %+.3f (away from the paper) and dev by %+.3f; it closes neither gap.'
                     % (eff['test']['sox_version_D1_minus_D2'], eff['dev']['sox_version_D1_minus_D2'])),
        dict(id='G2', topic='SoX rate settings (quality, phase, bandwidth, -c/-b, remix stage)',
             hypothesis='The lineage used non-default rate settings or a different chain.',
             evidence=['make_mixture.py:39, make_mixture_nooverlap.py:40 and Kaldi utils/data/resample_data_dir.sh all call `rate <fs>` '
                       'with no quality/phase/bandwidth option (SoX default: -h, linear phase, 95 %% band).',
                       'Full-meeting check (previously a 2 s excerpt): the Kaldi s5c chain `sox f -t wav - remix 1 | sox -R -t wav - -c 1 '
                       '-b 16 -t wav - rate 8000` = our PCM on %d/%d meetings; our command repeated = %d/%d.'
                       % (s['noble-kaldi-s5c-chain']['identical_meetings'], s['noble-kaldi-s5c-chain']['meetings'],
                          s['noble-hitachi-repeat']['identical_meetings'], s['noble-hitachi-repeat']['meetings']),
                       'sox -V3 effects chain (noble, 14.4.2 and 14.4.1 builds): input -> rate -> dither -> output.'],
             test='recipes/lseend_gap_20261202.py pcm (in-memory PCM comparison, no file written)',
             effect_on_DER=dict(eval=0.0, dev=0.0), officially_grounded=True,
             verdict='NO DIFFERENCE: identical PCM, so identical DER.'),
        dict(id='G3', topic='Dither draw (-R vs clock-seeded)',
             hypothesis='The authors ran the conversion without -R (Kaldi resample_data_dir.sh) and got a different dither draw.',
             evidence=['Registered diagnostic of 01:59 (not re-run): three clock-seeded draws, S=5.',
                       'Eval draws incl. -R: %s (sd %.3f); the paper lies %.1f sd below their mean.'
                       % (['%.3f' % v for v in t['sox_draws']['values']], t['sox_draws']['sd'], -t['sox_draws']['paper_minus_mean_in_sd']),
                       'Dev draws incl. -R: %s (sd %.3f); paper %.1f sd below; ES2011d alone moves %.2f pooled points (own DER %s).'
                       % (['%.3f' % v for v in d['sox_draws']['values']], d['sox_draws']['sd'], -d['sox_draws']['paper_minus_mean_in_sd'],
                          es['dither_spread_pooled_points'],
                          ['%.1f' % es['DER_by_run'][k] for k in ('PF-S5 (sox -R)', 'dither-draw1-S5', 'dither-draw2-S5', 'dither-draw3-S5')])],
             test='existing outputs dither/draw{1,2,3}; recipes/lseend_gap_20261202.py decomp',
             effect_on_DER=dict(eval_range=[min(t['sox_draws']['values']) - t['sox_draws']['values'][0],
                                            max(t['sox_draws']['values']) - t['sox_draws']['values'][0]],
                                dev_range=[min(d['sox_draws']['values']) - d['sox_draws']['values'][0],
                                           max(d['sox_draws']['values']) - d['sox_draws']['values'][0]]),
             officially_grounded=False,
             verdict='UNKNOWABLE (the authors\' draw is not recoverable). Every draw is above the paper; the -R draw is the lowest. '
                     'It can account for dev variation of the gap size but not for the eval gap (paper ~5 sd below the draws).'),
        dict(id='G4', topic='Input PCM format, channel, microphone',
             hypothesis='Different AMI audio (array/lapel/IHM sum), bit depth or channel selection.',
             evidence=['All 34 sources are Edinburgh Mix-Headset files, sha-locked, %s.' % sorted({(r['source']['samplerate'], r['source']['channels'],
                                                                                                         r['source']['subtype']) for r in pcm['per_meeting']}),
                       'Paper v2 tex:437/459 "AMI headset mix"; release ami_infer.yaml val_data_dir .../ami/mhs/data/test; s5c remix 1 '
                       'is the identity on the mono file (G2).',
                       'Scale: official plain-file reader gives float64 int16/32768 (kaldi_data.py:90); constant gain cancels in '
                       'logmel23_cummn except at the 1e-10 floor (01:59 scale diagnostic).'],
             test='soundfile.info on the 34 sources (pcm_variants.json); earlier sha locks',
             effect_on_DER=dict(eval=0.0, dev=0.0), officially_grounded=True,
             verdict='NO DIFFERENCE found: the paper and release point to exactly this mono 16-bit 16 kHz mix.'),
        dict(id='G5', topic='Reader path (plain file float64 vs Kaldi pipe float32)',
             hypothesis='The authors\' wav.scp used pipes (Kaldi style), so the official reader returned float32 and features were '
                        'computed in single precision.',
             evidence=['kaldi_data.load_wav: pipe branch sf.read(..., dtype="float32") (kaldi_data.py:75-80), file branch float64 '
                       '(kaldi_data.py:90). Both are official code paths; which one the authors used is not stated (the referenced '
                       'recipe materialises WAVs with wav-copy, run_prepare_shared.sh:215-228).'],
             test='Registered diagnostic D2 (`cat <paper-faithful WAV> |` in wav.scp), S=5, both splits, vs the paper-faithful run.',
             effect_on_DER=dict(eval=eff['test']['reader_D2_minus_PF'], dev=eff['dev']['reader_D2_minus_PF'],
                                oracle_sad_eval=eff['test']['oracle_reader_D2_minus_PF'],
                                oracle_sad_dev=eff['dev']['oracle_reader_D2_minus_PF'],
                                changed_decisions=dict(eval=decisions['splits']['test']['D2_vs_PF']['changed_decisions'],
                                                       dev=decisions['splits']['dev']['D2_vs_PF']['changed_decisions']),
                                max_abs_logit_difference=dict(eval=decisions['splits']['test']['D2_vs_PF']['max_abs_logit_difference'],
                                                              dev=decisions['splits']['dev']['D2_vs_PF']['max_abs_logit_difference'])),
             officially_grounded=False,
             verdict='NOT AN OFFICIAL ERROR: both are official branches; the recipe evidence favours plain files (our setting). '
                     'The size of the effect measures numerical (single vs double precision) sensitivity.'),
        dict(id='G6', topic='WAV boundaries, segmentation, UEM, reco2dur',
             hypothesis='The authors scored a different extent (segments instead of whole meetings, UEM, different reco2dur).',
             evidence=['Whole meetings, one chunk each (val_chunk_size 100000); extent = floor(floor(reco2dur*100)/10)*10 frames '
                       '(diarization_dataset.py:68-69, diarization_dataset_on_the_fly.py:74-75).',
                       'reco2dur equals the 8 kHz WAV length on all meetings: eval %s, dev %s.' % (
                           ext['splits']['test']['reco2dur_equals_8k_length'], ext['splits']['dev']['reco2dur_equals_8k_length']),
                       'A Kaldi wav-to-duration reco2dur (6 significant digits) changes the extent of %s by one 100 ms frame; the 16 kHz '
                       'length changes none. Reference speech outside the evaluated extent: eval %.2f s, dev %.2f s.' % (
                           ext['splits']['test']['meetings_where_kaldi6_changes_extent'] + ext['splits']['dev']['meetings_where_kaldi6_changes_extent'],
                           ext['splits']['test']['reference_speech_outside_extent_s'], ext['splits']['dev']['reference_speech_outside_extent_s']),
                       'No UEM in metrics.py (extent = reference + hypothesis); BUT whole-file UEM gives the same DER '
                       '(audit/lseend-divergence stage 3).'],
             test='recipes/lseend_gap_20261202.py extent',
             effect_on_DER=dict(bound_points=0.0004, note='at most one 100 ms frame (<= 5 heads) in one meeting'),
             officially_grounded=True, verdict='NO DIFFERENCE beyond a negligible bound.'),
        dict(id='G7', topic='Frame alignment (hop, centring, subsampling, label offset, RTTM time rounding, librosa version)',
             hypothesis='Labels or hypotheses are shifted relative to the authors\' (frame grid, rounding, STFT version).',
             evidence=['All alignment steps are official code: STFT win 200 / hop 80 / FFT 256, librosa center=True (feature.py:166-191), '
                       'subsample [::10] (feature.py:133), labels np.rint(t*100) (feature.py:305-308), hypothesis Segment(s*10, e*10) '
                       '(metrics.py:65-69), label_delay 0 (YAML).',
                       'BUT RTTM times have <= 2 decimals except 2 of 16,157 eval+dev lines (3 decimals): the 10 ms grid is exact.',
                       'librosa: requirements.txt is unpinned; 0.9.2 (ours) and 0.10.2.post1 (latest 0.10 before arXiv v1) give '
                       'bit-identical official features on %d/%d meetings; the author example output needs constant padding (librosa '
                       '>= 0.9), evidence/inputs/lseend-release-example-stft-padding.json.' % (feat_equal, len(f092['meetings'])),
                       'The centred-hypothesis variant (audit D2, -0.30) has no code basis and is not adopted.'],
             test='recipes/lseend_gap_20261202.py features (two librosa versions); RTTM precision count',
             effect_on_DER=dict(eval=0.0, dev=0.0), officially_grounded=True,
             verdict='NO DIFFERENCE.'),
        dict(id='G8', topic='Reference (annotation version, RTTM source)',
             hypothesis='The authors used another version of the reference RTTMs.',
             evidence=['Full BUTSpeechFIT/AMI-diarization-setup history (cloned 2026-12-02): per-meeting only_words RTTMs were added '
                       'in 126863e (2020-12-23) and never changed; 5a7aeca (2023-10-17) only added concatenated files; HEAD 2509d89 = '
                       'our copy (diff -r empty).',
                       'Table II overlap 13.4/14.1/14.6 = only_words 13.39/14.13/14.58 (word_and_vocalsounds 15.70/16.49/16.16 does not fit).'],
             test='git log/diff on the full clone (.artifacts/outputs/lseend-gap-20261202/downloads/but-ami-setup-full)',
             effect_on_DER=dict(eval=0.0, dev=0.0), officially_grounded=True,
             verdict='NO DIFFERENCE: any clone the authors could have made gives our reference.'),
        dict(id='G9', topic='Scorer settings and package versions',
             hypothesis='Collar, median, threshold, overlap handling, aggregation or pyannote version differ.',
             evidence=['Paper tex:517: threshold 0.5, no collar for AMI; README:35 median 1 for AMI; overlap is scored; metrics.py:80 '
                       '"mean der" = pooled error / pooled speech (not a per-meeting mean).',
                       'requirements.txt leaves pyannote unpinned; ours pyannote.core 5.0.0 / pyannote.metrics 3.2.1 are the latest '
                       'releases from 2022-12-15 / 2022-06-20 until 6.0.0rc1 / 4.0.0rc1 (2025-02), so an unpinned install before '
                       'arXiv v1 (2024-10-09) gives these versions (PyPI release dates).',
                       'Literal metrics.py __main__ (collar 50, median 11) contradicts README and paper; the 100 ms preliminary_DER '
                       '(S=5: 20.518 / 20.942) is the authors\' intermediate metric and is reported only.'],
             test='code reading; PyPI JSON',
             effect_on_DER=dict(eval=0.0, dev=0.0), officially_grounded=True, verdict='NO DIFFERENCE.'),
        dict(id='G10', topic='Checkpoint and configuration',
             hypothesis='The released ami.ckpt or the release YAML differs from the paper\'s model configuration.',
             evidence=['ami.ckpt tensors match paper Sec. IV-B (tex:474): encoder 4 layers, FF 1024; decoder 2 layers, FF 2048; 4 heads, '
                       '256 units; conformer depthwise kernel 16; look-ahead conv kernel 19 (model.cnn 256x256x19 = +-9 frames); '
                       'retention decay buffers 0 (gamma = 1); input 345 = 23 x 15.',
                       'YAML: context 7, subsampling 10, 23 mel, hop 80, win 200, recurrent_chunk_size 500 (= 50 s, tex:506), '
                       'label_delay 0. n_fft 1024 is not read by the dataset (FFT 256 from the window).',
                       'The checkpoint is a bare state dict (229 tensors) without hyper-parameters or epoch (deep-search F8), so '
                       'whether it is the Table VII model cannot be checked; the commented AMI table rows (tex:1076-1091) show '
                       'that the authors produced several AMI models.'],
             test='torch.load of the released ami.ckpt (CPU), tensor shapes and decay buffers',
             effect_on_DER=dict(eval=None, dev=None, note='identity unknowable; no configuration field differs'),
             officially_grounded=True, verdict='NO CONFIGURATION DIFFERENCE; checkpoint identity remains an undisclosed unknown.'),
        dict(id='G11', topic='max_speakers (not re-run)',
             hypothesis='S differs (4 release YAML, 5 paper rule, 8 "arbitrarily").',
             evidence=['Measured 03:31: S4 21.130 / 21.287, S5 20.993 / 21.451, S8 20.562 / 21.984 (eval / dev).'],
             test='existing runs', effect_on_DER=dict(eval_S4_minus_S5=pfj['max_speakers_effect_on_paper_faithful_input']['test']['S4']['DER'] - pfj['max_speakers_effect_on_paper_faithful_input']['test']['S5']['DER'],
                                                    dev_S4_minus_S5=pfj['max_speakers_effect_on_paper_faithful_input']['dev']['S4']['DER'] - pfj['max_speakers_effect_on_paper_faithful_input']['dev']['S5']['DER']),
             officially_grounded=True, verdict='KNOWN CONFLICT, already reported; no new evidence; no reading closes both gaps.'),
        dict(id='G12', topic='Numerical environment (authors used GPU)',
             hypothesis='GPU vs CPU arithmetic changes decisions enough to explain the gap.',
             evidence=['Earlier control (evidence/inputs/lseend-ami-backend-control.json): CUDA vs CPU on IS1008a, max |logit diff| '
                       '0.008, 0 changed decisions.',
                       'D2 (single-precision features) is a CPU proxy for small numerical perturbations (G5).'],
             test='existing control + D2', effect_on_DER=dict(proxy_eval=eff['test']['reader_D2_minus_PF'], proxy_dev=eff['dev']['reader_D2_minus_PF']),
             officially_grounded=False, verdict='NOT TESTED ON GPU (no GPU by rule); the CPU proxy bounds it.'),
        dict(id='G13', topic='Where the gap lives (per-meeting miss / false alarm / confusion)',
             hypothesis='The residual is concentrated in a component or meeting that points to a specific cause.',
             evidence=['Gap in scored error time: eval %.0f s of %.0f s speech, dev %.0f s of %.0f s.' % (
                           t['gap_seconds'], t['pooled_by_run']['PF-S5 (sox -R)']['raw']['total_frames'] / 100,
                           d['gap_seconds'], d['pooled_by_run']['PF-S5 (sox -R)']['raw']['total_frames'] / 100),
                       'Raw minus oracle-SAD DER: paper %.2f / %.2f, ours %.2f / %.2f; oracle-SAD gap +%.2f / +%.2f (> raw gap). Our '
                       'SAD-attributable error is smaller than the paper\'s and the excess is in speaker assignment (confusion and '
                       'overlap), not in speech detection, so input level, extent or UEM effects (which act on miss / false alarm) '
                       'do not fit; caveat: the oracle-SAD rows use the local line-61 patch.' % (
                           t['raw_minus_oracle']['paper'], d['raw_minus_oracle']['paper'], t['raw_minus_oracle']['ours']['PF-S5 (sox -R)'],
                           d['raw_minus_oracle']['ours']['PF-S5 (sox -R)'], t['oracle_gap_points'], d['oracle_gap_points']),
                       'IB4002 (dev) DER %.1f %% (miss %.1f, confusion %.1f) = %.1f %% of the dev error, identical in all inputs and S: '
                       'one head is active 1,118 s and the other heads ~24 s (speaker-count collapse); audio energy vs reference '
                       'activity peaks at lag 0, so it is not an alignment error.' % (ib['DER'], ib['miss'], ib['confusion'],
                                                                                       100 * ib['share_of_pooled_error']),
                       'Most input-sensitive meetings: eval %s; dev %s (uid, own DER spread, pooled points over the four SoX draws).' % (
                           t['meetings_by_dither_spread'][:3], d['meetings_by_dither_spread'][:3])],
             test='recipes/lseend_gap_20261202.py decomp (stored score.json files)',
             effect_on_DER=dict(eval=None, dev=None), officially_grounded=False,
             verdict='LOCATED in speaker assignment of a few chaotic meetings; no official cause identified.'),
    ]
    record = dict(
        model='LS-EEND', created='2026-12-02', stream='LSE (10-hour directive), CPU only',
        registration='PROTOCOL.md "## Registered 2026-12-02 10:15 KST: LS-EEND residual-gap analysis (LSE stream) ..."',
        question='Does any officially grounded difference explain the paper-faithful residual (S=5, metrics.py 10 ms): eval 20.993 vs '
                 '20.76 (+0.233), dev 21.451 vs 20.97 (+0.481)?',
        paper=PAPER, diagnostics_measured=runs, diagnostic_effects=eff, hypotheses=hyps,
        conclusion=('No officially grounded difference was found. Every knowable input, alignment, reference, scorer, package and '
                    'configuration item either equals the official lineage bit for bit or has a negligible bound. The remaining '
                    'candidates are undisclosed or unknowable (the authors\' 8 kHz files: SoX version family and dither draw; '
                    'checkpoint identity; max_speakers conflict; GPU arithmetic). Input-level perturbations of the size of one '
                    'dither LSB or a SoX version change move the pooled DER by amounts comparable to the gap, concentrated in a few '
                    'meetings whose speaker assignment flips. No fix was registered and no paper-faithful result was re-run.'),
        status=dict(A_strict='MISMATCH (unchanged)', B_paper_faithful='yes, residual eval +0.233 / dev +0.481 (unchanged)',
                    C_implementation='COMPLETE (unchanged)',
                    reason='no new officially grounded error; diagnostics never replace results'),
        resources=dict(cpu='nice -n 10 taskset -c 12-15', gpu='none',
                       note='D1/D2 first started 4 processes at 10:14-10:16; after the coordinator RAM limit (10:18, <= 2 processes) '
                            'the two D2 processes were stopped at 10:19 (partial dirs kept as aborted-1019-run-*-S5) and D2 re-ran '
                            'sequentially after D1 (recipes/lseend_gap_20261202_d2.sh).'),
        commands=dict(
            sox_builds='cd <scratch>/sox-<v> && ./configure --disable-shared --enable-static --without-<optional formats> && make -j4 '
                       '&& make install (copied to .artifacts/outputs/lseend-gap-20261202/tools/inst-<v>)',
            pcm='nice -n 10 taskset -c 12-15 .artifacts/env/lseend/bin/python -I -B recipes/lseend_gap_20261202.py pcm',
            stage='.artifacts/env/lseend/bin/python -I -B recipes/lseend_gap_20261202.py stage',
            diagnostics='setsid nohup bash recipes/lseend_gap_20261202.sh > .artifacts/outputs/lseend-gap-20261202/logs/driver.log 2>&1 < /dev/null & ; '
                        'setsid nohup bash recipes/lseend_gap_20261202_d2.sh > .artifacts/outputs/lseend-gap-20261202/logs/driver-d2.log 2>&1 < /dev/null &',
            inner='.artifacts/env/lseend/bin/python -I -B recipes/lseend_paperfaithful_20261202.py infer --data <diag>/data-<split> --bound 5 '
                  '--run <diag>/run-<split>-S5 --tree .artifacts/src/lseend/LS-EEND --overlay .artifacts/env/lseend-lightning-overlay',
            analysis='... recipes/lseend_gap_20261202.py {extent,decomp,dither,compare}; features [--librosa-site '
                     '.artifacts/outputs/lseend-gap-20261202/downloads/librosa-0.10.2/site] --dump IS1008a',
            record='.artifacts/env/lseend/bin/python -I recipes/lseend_gap_20261202_record.py'),
        files=dict(script_sha256=sha(BASE / 'recipes/lseend_gap_20261202.py'), driver_sha256=sha(BASE / 'recipes/lseend_gap_20261202.sh'),
                   driver_d2_sha256=sha(BASE / 'recipes/lseend_gap_20261202_d2.sh'),
                   outputs='.artifacts/outputs/lseend-gap-20261202 (pcm/, extent/, decomp/, features/, D1-sox1441/, D2-pipe-control/, '
                           'tools/, downloads/, logs/)'))
    (BASE / 'evidence/inputs/lseend-gap-20261202.json').write_text(json.dumps(record, indent=1, allow_nan=False) + '\n')
    print(json.dumps(dict(runs=runs, effects=eff), indent=1))


if __name__ == '__main__':
    main()
