"""Write the LS-EEND paper-faithful record (evidence JSON + paper-faithful CSV) from the collected runs.

    env/lseend/bin/python -I recipes/lseend_paperfaithful_20261202_record.py
Reads .artifacts/outputs/lseend-paperfaithful-20261202/summary.json (written by lseend_paperfaithful_20261202.py collect) and the
stored soxr-input records; writes evidence/inputs/lseend-paperfaithful-20261202.json and
research_baseline/paper_faithful/lseend_20261202.csv. Nothing is re-inferred or re-scored here.
"""
import csv
import hashlib
import json
from pathlib import Path
import statistics

BASE = Path(__file__).resolve().parents[1]
ROOT = (BASE / '.artifacts').resolve()
OUT = ROOT / 'outputs/lseend-paperfaithful-20261202'
EVIDENCE = BASE / 'evidence/inputs/lseend-paperfaithful-20261202.json'
CSV = BASE / 'research_baseline/paper_faithful/lseend_20261202.csv'
PAPER = {'test': {'raw': 20.76, 'oracle': 16.66}, 'dev': {'raw': 20.97, 'oracle': 16.74}}
HITACHI = ROOT / 'src/hitachi-eend-data-recipe'
LSEEND = ROOT / 'src/lseend'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def rel(path):
    path = Path(path)
    try:
        return '.artifacts/' + str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path.resolve().relative_to(BASE))


def cell(run, kind):
    r = run[kind]
    return dict(DER_percent=r['DER_percent'], miss_percent=r['miss_percent'], false_alarm_percent=r['false_alarm_percent'],
                confusion_percent=r['confusion_percent'], components=r['components'])


def soxr_readings():
    """Stored readings on the earlier ffmpeg-soxr input (registered evaluator, metrics.py 10 ms)."""
    out = {}
    for split in ('test', 'dev'):
        native = read(ROOT / f'outputs/lseend-native-{split}/score.json')
        oracle4 = ROOT / f'outputs/lseend-native-{split}-oracle-sad/score.json'
        five = read(BASE / f'evidence/inputs/lseend-training-max-{split}.json')['scores']
        eight = read(BASE / f'evidence/inputs/lseend-speaker-bound-8-{split}.json')['scores']
        comp = native['components']
        out[split] = {
            'S4': dict(raw=100 * (comp['missed detection'] + comp['false alarm'] + comp['confusion']) / comp['total'],
                       raw_components=comp, oracle=read(oracle4)['DER_percent'] if oracle4.exists() else None,
                       source=[rel(ROOT / f'outputs/lseend-native-{split}/score.json'), rel(oracle4)],
                       installations='A = B (Track B review VERIFIED, audit/trackb-review-lseend-20261130/VERDICT.json)'),
            'S5': dict(raw=five['standard']['DER_percent'], raw_components=five['standard']['components'],
                       oracle=five['oracle']['DER_percent'], source=[f'evidence/inputs/lseend-training-max-{split}.json'],
                       installations='A only'),
            'S8': dict(raw=eight['standard']['DER_percent'], raw_components=eight['standard']['components'],
                       oracle=eight['oracle']['DER_percent'], source=[f'evidence/inputs/lseend-speaker-bound-8-{split}.json'],
                       installations='A only')}
    return out


def evidence_list():
    hit = 'https://github.com/hitachi-speech/EEND/blob/b851eecd8d7a966487ed3e4ff934a1581a73cc9e/'
    fs = 'https://github.com/Audio-WestlakeU/FS-EEND/blob/adcdde1327bc731cc4e718aa009b8d78317388e5/'
    return [
        dict(id='E1', topic='AMI audio', status='OFFICIAL CONFIRMED',
             claim='The paper evaluates the AMI headset mix (Mix-Headset) recordings; the release AMI data directory is ami/mhs/data.',
             source='arXiv 2410.06670 v2 bare_jrnl_new.tex:437,459 ("AMI head set mix recordings", "AMI headset mix"); v1 '
                    'bare_jrnl_new_sample4.tex:381; ' + fs + 'LS-EEND/conf/spk_onl_conformer_retention_enc_dec_nonautoreg_ami_infer.yaml#L76',
             sha256={'v1_sources': 'a5f84591da88337b9850eb85a6067b19da0dce41ae7fc0010c36d3d215085334',
                     'v2_sources': 'bb525f5acd99afc46c8f5808b2003ab0bbde0bfab5ff78408038c1705497c34e'}),
        dict(id='E2', topic='8 kHz statement', status='OFFICIAL CONFIRMED (no tool named)',
             claim='AMI is down-sampled to 8 kHz "to align with the sampling rate of the simulated dataset"; no tool, option or dither is named anywhere.',
             source='v2 tex:468; v1 tex:390; ' + fs + 'LS-EEND/README.md#L37; repository history pickaxe (research_baseline/deep-search-20261130/lseend.json)'),
        dict(id='E3', topic='official data-preparation pointer', status='OFFICIAL CONFIRMED',
             claim='The official README sends kaldi-style data preparation to Hitachi EEND egs/callhome/v1/run_prepare_shared.sh, and the paper '
                   'follows the simulation recipe of [horiguchi2022online].',
             source=fs + 'README.md#L38 ; v2 tex:390 ; v1 tex:316', sha256={'README.md': sha(LSEEND / 'README.md')}),
        dict(id='E4', topic='16->8 kHz command in the referenced recipe', status='OFFICIAL LINEAGE (code)',
             claim='make_mixture.py converts every source utterance and the 16 kHz MUSAN noise with resample_cmd = "sox -R -t wav - -t wav - rate {}" '
                   '("-R" forces the default random seed for reproducibility), --rate=8000 in run_prepare_shared.sh; MUSAN is kept at 16 kHz '
                   'by local/make_musan.py; simu_opts_overlap=yes selects make_mixture.py.',
             source=hit + 'eend/bin/make_mixture.py#L38-L39 (applied at L76-L77, L100); ' + hit + 'egs/callhome/v1/run_prepare_shared.sh#L45 '
                    '(overlap yes), #L107-L112 (MUSAN), #L159-L162, #L196 (--rate=8000); ' + hit + 'egs/callhome/v1/local/make_musan.py#L7',
             sha256={'make_mixture.py': sha(HITACHI / 'eend/bin/make_mixture.py'),
                     'run_prepare_shared.sh': sha(HITACHI / 'egs/callhome/v1/run_prepare_shared.sh'),
                     'make_musan.py': sha(HITACHI / 'egs/callhome/v1/local/make_musan.py')}),
        dict(id='E5', topic='other lineage converters', status='LINEAGE (code)',
             claim='Hitachi make_mixture_nooverlap.py uses the same SoX rate effect without -R; EEND-vector-clustering eend/bin/make_mixture.py is a '
                   'symlink to the Hitachi file; Kaldi utils/data/resample_data_dir.sh appends "sox -t wav - -c 1 -b 16 -t wav - rate $freq |" '
                   '(no -R). Every lineage converter is SoX rate at default quality; none uses ffmpeg, soxr, librosa or torchaudio.',
             source=hit + 'eend/bin/make_mixture_nooverlap.py#L40 ; https://github.com/nttcslab-sp/EEND-vector-clustering/tree/'
                    'dd1a0cda6b0f61ad5c7eefb47dfc4be67227cb8b/eend/bin (make_mixture.py -> ../../tools/EEND/eend/bin/make_mixture.py) ; '
                    'https://github.com/kaldi-asr/kaldi/blob/e02e35f0254bb033fab73d1df99fc34123e31d56/egs/wsj/s5/utils/data/resample_data_dir.sh#L40-L42',
             sha256={'make_mixture_nooverlap.py': sha(HITACHI / 'eend/bin/make_mixture_nooverlap.py'),
                     'kaldi resample_data_dir.sh (e02e35f)': '2fd2c4c8571b74ff8fc340156b459d367d4623a6c3705c654b7dcaa30d9af168'}),
        dict(id='E6', topic='Kaldi s5c chain = Hitachi command', status='MEASURED',
             claim='s5c wav.scp "sox <f> -t wav - remix 1 |" is the identity on the mono Mix-Headset file, and "| sox -R -t wav - -c 1 -b 16 -t wav - '
                   'rate 8000" gives the same PCM as the Hitachi command (2 s IS1008a excerpt, 0/16000 samples differ). SoX -V3 effects chain of '
                   'both: input -> rate -> dither -> output (automatic TPDF dither to 16 bit).',
             source='measured 2026-12-02 01:5x with .artifacts/tools/sox (SoX 14.4.2); s5c prepare_data.py write_wav per research_baseline/deep-search-20261130/lseend.json'),
        dict(id='E7', topic='official reader and PCM scale', status='OFFICIAL CONFIRMED (code)',
             claim='kaldi_data.load_wav reads plain files with soundfile (float64 = int16/32768) and pipes as float32; feature.transform '
                   'logmel23_cummn = log10(max(mel, 1e-10)) minus the cumulative mean, so a constant gain cancels except where mel power < 1e-10.',
             source=fs + 'LS-EEND/datasets/kaldi_data.py#L68-L91 ; ' + fs + 'LS-EEND/datasets/feature.py#L44-L130 ; #L166-L191 (stft, FFT 256)',
             sha256={'kaldi_data.py': sha(LSEEND / 'LS-EEND/datasets/kaldi_data.py'), 'feature.py': sha(LSEEND / 'LS-EEND/datasets/feature.py')}),
        dict(id='E8', topic='evaluation audio as files', status='LINEAGE (code)',
             claim='The referenced recipe materialises evaluation audio as WAV files listed in wav.scp (wav-copy), i.e. plain-file reading.',
             source=hit + 'egs/callhome/v1/run_prepare_shared.sh#L215-L228'),
        dict(id='E9', topic='reference RTTM', status='STATISTICAL + LINEAGE',
             claim='BUT AMI-diarization-setup (2509d89) only_words gives the Table II overlap 13.39/14.13/14.58 % (paper 13.4/14.1/14.6); '
                   'word_and_vocalsounds 15.70/16.49/16.16 % does not; Kaldi s5c (named by the first author, FS-EEND#7) uses only_words; '
                   'EEND-EDA TASLP (identical Table II AMI rows) uses the BUT/VBx setup.',
             source='audit/lseend-divergence/REPORT.md stage 2a; evidence/inputs/lseend-paper-population.json; '
                    'https://github.com/Audio-WestlakeU/FS-EEND/issues/7#issuecomment-1859605451 ; https://arxiv.org/abs/2106.10654'),
        dict(id='E10', topic='features / frames', status='OFFICIAL CONFIRMED',
             claim='23 log-mel every 10 ms (STFT 200/80 at 8 kHz), splice +-7, subsampling 10 -> 100 ms model frames; labels at 10 ms via '
                   'np.rint(t*rate/frame_shift).',
             source='v2 tex:472; ' + fs + 'LS-EEND/datasets/feature.py#L280-L316 ; ami_infer.yaml data block'),
        dict(id='E11', topic='checkpoint and program', status='OFFICIAL PARTIAL',
             claim='ami.ckpt (sha256 5b1df8f0..., README Drive id 1Zbc-8fXr_9kydjYS5SAeIaYDr6O1Ik74) is the file ami_infer.yaml:22 loads; '
                   'README inference program train_dia_fintun_real.py --test_from_folder; the only code change is the key rename the official '
                   'streaming entry performs (streaming_infer_dia.py:128-129). Not shown to be the Table VII model (no checksum, no date).',
             source=fs + 'LS-EEND/README.md#L20-L24 ; ' + fs + 'LS-EEND/streaming_infer_dia.py#L128-L129 ; patches/lseend-real-checkpoint.patch'),
        dict(id='E12', topic='evaluator', status='OFFICIAL CONFIRMED (registered earlier)',
             claim='metrics.py gen_ref with 10 ms reference labels, collar 0, median 1 (README:35), threshold 0.5; the 100 ms test-step value is '
                   'the authors\' "preliminary_DER" (commits 805ab3c/8969648).',
             source='research_baseline/deep-search-20261201/lseend.json F1-F5; ' + fs + 'LS-EEND/metrics.py#L13-L112 ; v2 tex:517'),
        dict(id='E13', topic='max_speakers', status='CONFLICTING (three official readings); paper-faithful = 5 by the paper rule',
             claim='Paper rule: S = maximum number of speakers in the training set (v1 tex:256, v2 tex:330). Release infer YAMLs apply it as the '
                   'adaptation-set maximum for CALLHOME (7 = Table II Part 1 2-7), DIHARD II/III (10) and simulated (8), but set AMI to 4 '
                   '(ami_infer.yaml:48); AMI Train has 3-5 speakers (Table II, v2 tex:459; EN2001a/d/e). Training labels every speaker '
                   '(num_speakers empty) with max(n_spks)+2 attractors, so max_speakers acts only at test time. v2 tex:1414 / v1 tex:1239: '
                   '"the maximum number of speakers is arbitrarily set to 8 in this work".',
             source=fs + 'LS-EEND/conf (all *_infer.yaml line 48); ' + fs + 'LS-EEND/train/oln_tfm_enc_dec_spk_pit_on_the_fly.py#L60-L80 , #L215 , '
                    '#L238 ; ' + fs + 'LS-EEND/datasets/feature.py#L293-L295 ; https://github.com/Audio-WestlakeU/FS-EEND/commit/635691fbc8b8d6957014e17c7d51a88d3fe0feee ; '
                    'evidence/inputs/lseend-speaker-limit.json'),
        dict(id='E14', topic='author AMI acquisition', status='THIRD-PARTY CLUE',
             claim='The first author used Kaldi AMI recipes (s5b/s5c download broken for him, 2023-12-17/18) and asked about egs/ami/s5c; '
                   'no post names a resampler.',
             source='https://github.com/kaldi-asr/kaldi/issues/4848 ; https://github.com/kaldi-asr/kaldi/issues/4895 ; '
                    'https://github.com/Audio-WestlakeU/FS-EEND/issues/7'),
        dict(id='E15', topic='re-check of official channels 2026-12-02', status='UNCHANGED',
             claim='FS-EEND HEAD = refs/heads/main = adcdde13 (git ls-remote 2026-12-02 01:53 KST); arXiv 2410.06670 latest v2 (2025-09-08, export '
                   'API); 31 issues, latest update 2026-09-22; pushed_at 2026-05-07.',
             source='https://github.com/Audio-WestlakeU/FS-EEND ; https://export.arxiv.org/api/query?id_list=2410.06670'),
        dict(id='E16', topic='other AMI setups', status='NOT APPLICABLE',
             claim='BUT DiaPer (3c4af3c) and pyannote evaluate AMI at 16 kHz; EEND-EDA TASLP says "downsampled to 8 kHz" without a tool; '
                   'third-party LS-EEND ONNX/CoreML ports resample with librosa (their own choice). None is an LS-EEND author source.',
             source='https://github.com/BUTSpeechFIT/DiaPer/blob/3c4af3cbc8e9c1840a276cc07f2c564adcd6bb2e/README.md ; '
                    'research_baseline/deep-search-20261130/lseend.json'),
        dict(id='E17', topic='earlier measurements reused', status='MEASURED (earlier)',
             claim='Same SoX -R command on both splits at S=4 (X variant, A only, 2026-11-29): 21.130 / 21.287; reading the WAV through a pipe '
                   '(float32) instead of a file (float64): 0 changed decisions on IS1008a; SoX dither alone moves 900 of 53,812 decisions on TS3004a.',
             source='evidence/inputs/lseend-ami-upstream-sox-{test,dev}.json; evidence/inputs/lseend-kaldi-reader.json; '
                    'evidence/inputs/lseend-ami-dither-decisions.json'),
    ]


def main():
    summary = read(OUT / 'summary.json')
    runs = summary['runs']
    soxr = soxr_readings()
    prep = {f'{side}-{split}': read(OUT / side / f'data-{split}' / 'prepare.json') for side in ('A', 'B') for split in ('test', 'dev')}
    tree = read(OUT / 'B/tree/tree.json')
    measured, rows = {}, []
    labels = {5: ('paper_faithful_S5', 'PAPER_FAITHFUL', 'MEASURED'),
              4: ('official_config_S4', 'OFFICIAL_CONFIG', 'MEASURED'),
              8: ('third_reading_S8', 'PAPER_FAITHFUL', 'MEASURED_ALTERNATIVE_READING (S=8; not the registered paper-faithful reading)')}
    for bound, (name, track, status) in labels.items():
        measured[name] = {}
        for split in ('test', 'dev'):
            a, b = runs.get(f'A/run-{split}-S{bound}'), runs.get(f'B/run-{split}-S{bound}')
            if not a:
                continue
            entry = dict(A=dict(raw=cell(a, 'raw'), oracle_sad=cell(a, 'oracle_sad'), lightning_preliminary_DER=a['lightning_preliminary_DER']),
                         B=dict(raw=cell(b, 'raw'), oracle_sad=cell(b, 'oracle_sad')) if b else None,
                         paper=PAPER[split],
                         abs_difference_points_A=dict(raw=abs(a['raw']['DER_percent'] - PAPER[split]['raw']),
                                                      oracle_sad=abs(a['oracle_sad']['DER_percent'] - PAPER[split]['oracle'])),
                         signed_difference_points_A=dict(raw=a['raw']['DER_percent'] - PAPER[split]['raw'],
                                                         oracle_sad=a['oracle_sad']['DER_percent'] - PAPER[split]['oracle']),
                         same_bound_on_soxr_input=dict(raw=soxr[split][f'S{bound}']['raw'], oracle_sad=soxr[split][f'S{bound}']['oracle'],
                                                       source=soxr[split][f'S{bound}']['source']),
                         preprocessing_effect_points=dict(raw=a['raw']['DER_percent'] - soxr[split][f'S{bound}']['raw']),
                         sources=[rel(OUT / 'A' / f'run-{split}-S{bound}' / 'score.json')] + ([rel(OUT / 'B' / f'run-{split}-S{bound}' / 'score.json')] if b else []))
            measured[name][split] = entry
            for kind, metric in (('raw', 'DER'), ('oracle_sad', 'DER (oracle SAD)')):
                pv = PAPER[split]['raw' if kind == 'raw' else 'oracle']
                va = a[kind]['DER_percent']
                vb = b[kind]['DER_percent'] if b else None
                cond = ('AMI headset mix, online, ' + ('raw' if kind == 'raw' else 'with oracle SAD') +
                        f'; max_speakers {bound}; 8 kHz = sox -R rate 8000 (Hitachi make_mixture.py:39)')
                st = status if kind == 'raw' else status.split(' ')[0] + ' (oracle SAD needs the local line-61 patch; scorer metrics.py 10 ms)'
                rows.append(dict(model='LS-EEND', component=f'ami.ckpt, README test program, max_speakers {bound}',
                                 paper_table='Table VII (tab:DERs4)', paper_condition=cond, dataset='AMI Mix-Headset (BUT only_words)',
                                 split='eval' if split == 'test' else 'dev', metric=metric + ' %', paper_value=pv,
                                 ours_A=round(va, 6), ours_B=round(vb, 6) if vb is not None else '', abs_diff_A=round(abs(va - pv), 6),
                                 rel_diff_A_percent=round(100 * (va - pv) / pv, 4), track=track, status=st,
                                 official_checkpoint='yes', official_dataset='yes',
                                 source_record='evidence/inputs/lseend-paperfaithful-20261202.json; ' + entry['sources'][0]))
    for split in ('test', 'dev'):
        s4 = soxr[split]['S4']
        pv = PAPER[split]['raw']
        rows.append(dict(model='LS-EEND', component='ami.ckpt, README test program, max_speakers 4 (release YAML)',
                         paper_table='Table VII (tab:DERs4)', paper_condition='AMI headset mix, online, raw; 8 kHz = ffmpeg aresample soxr (our earlier choice, no official basis)',
                         dataset='AMI Mix-Headset (BUT only_words)', split='eval' if split == 'test' else 'dev', metric='DER %', paper_value=pv,
                         ours_A=round(s4['raw'], 6), ours_B=round(s4['raw'], 6), abs_diff_A=round(abs(s4['raw'] - pv), 6),
                         rel_diff_A_percent=round(100 * (s4['raw'] - pv) / pv, 4), track='TRACK_B',
                         status='MEASURED (Track B VERIFIED 2026-11-30; Strict MISMATCH)', official_checkpoint='yes', official_dataset='yes',
                         source_record='master_evaluation.csv; ' + s4['source'][0]))
    not_run = [
        ('Table III (tab:DERs2)', 'Sim{1-8}spk simulated mixtures (released simu_1-8spk.ckpt)', 'simulated (SWBD/SRE)', 'test',
         'NOT_RUN: test mixtures are built from LDC Switchboard/SRE corpora (paid, out of the zero-cost scope); no released test set'),
        ('Table IV (tab:DERs3)', 'CALLHOME Part 2 (released ch.ckpt)', 'CALLHOME', 'Part 2', 'NOT_RUN: LDC2001S97 (paid)'),
        ('Table V (tab:DERs5)', 'DIHARD II eval (released dih2.ckpt)', 'DIHARD II', 'eval', 'NOT_RUN: LDC2022S06/S07 (paid)'),
        ('Table VI (tab:DERs6)', 'DIHARD III eval (released dih3.ckpt)', 'DIHARD III', 'eval', 'NOT_RUN: LDC2022S12/S14 (paid; one public sample only)'),
        ('Table VIII (tab:rtf) / Fig. RTF', 'real-time factor', 'n/a', 'n/a', 'NOT_RUN as a paper cell: hardware-dependent; our CPU RTF is reported in the evidence JSON'),
        ('Table IX (tab:DERs1)', 'ablations incl. AMI Dev/Eval columns', 'AMI', 'dev/eval', 'NOT_RUN: ablation checkpoints (Sim{1-4} pre-trained variants) are not released'),
        ('Fig. 3 (fig:der_dev)', 'DER vs audio length, AMI Dev', 'AMI', 'dev', 'NOT_RUN in this track: curve read earlier as a diagnostic (evidence/inputs/lseend-ami-figure3-curve.json); per-model points need unreleased 200/400/800 s checkpoints'),
    ]
    for table, cond, data, split, why in not_run:
        rows.append(dict(model='LS-EEND', component=cond, paper_table=table, paper_condition=cond, dataset=data, split=split,
                         metric='RTF' if 'rtf' in table else 'DER %',
                         paper_value='', ours_A='', ours_B='', abs_diff_A='', rel_diff_A_percent='', track='PAPER_FAITHFUL', status=why,
                         official_checkpoint='yes' if 'released' in cond else 'no', official_dataset='no', source_record='evidence/inputs/lseend-paperfaithful-20261202.json'))
    CSV.parent.mkdir(parents=True, exist_ok=True)
    columns = ['model', 'component', 'paper_table', 'paper_condition', 'dataset', 'split', 'metric', 'paper_value', 'ours_A', 'ours_B',
               'abs_diff_A', 'rel_diff_A_percent', 'track', 'status', 'official_checkpoint', 'official_dataset', 'source_record']
    with CSV.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)

    ab = summary['a_vs_b']
    ab_ok = len(ab) == 6 and all(v['pcm_identical'] and v['h5_identical'] and v['raw_components_equal'] and v['oracle_components_equal']
                                 for v in ab.values())
    pcm_x = all(r.get('equal_to_x_run_wav') for k in ('A-test', 'A-dev', 'B-test', 'B-dev') for r in prep[k]['records'])
    kaldi = all(all(prep[k]['kaldi_files_equal_to_native_run'].values()) for k in prep)
    timing = {k: dict(rtf_end_to_end=v['timing']['rtf_end_to_end'], wall_seconds=v['timing']['wall_seconds'],
                      audio_seconds=v['timing']['audio_seconds'], peak_rss_GiB=v['timing']['max_rss_kbytes'] / 2 ** 20,
                      user_cpu_seconds=v['timing']['user_seconds'])
              for k, v in runs.items()}
    scale = {}
    for split in ('test', 'dev'):
        recs = prep[f'A-{split}']['records']
        scale[split] = dict(
            meetings_with_floored_mel_bins=sum(1 for r in recs if r['scale_diagnostic']['floored_mel_bins_float_scale'] > 0),
            floored_mel_bins={r['uid']: r['scale_diagnostic']['floored_mel_bins_float_scale'] for r in recs},
            max_abs_feature_difference_float_vs_int16={r['uid']: r['scale_diagnostic']['max_abs_feature_difference_float_vs_int16_scale'] for r in recs},
            zero_samples_8k={r['uid']: r['zero_samples'] for r in recs},
            sox_clipping_warnings={r['uid']: r['sox_stderr'] for r in recs if r['sox_stderr']})
    draws = summary.get('clock_seeded_draws_S5', {})
    unstable = {}
    for split in ('test', 'dev'):
        keys = {'R (-R draw)': f'A/run-{split}-S5'}
        keys.update({f'clock draw {d}': f'dither/draw{d}/run-{split}-S5' for d in (1, 2, 3)})
        if not all(k in runs for k in keys.values()):
            continue
        per = {name: runs[k]['raw']['per_recording'] for name, k in keys.items()}
        rows_ = {}
        for uid in per['R (-R draw)']:
            der = {n: 100 * (c[uid]['missed detection'] + c[uid]['false alarm'] + c[uid]['confusion']) / c[uid]['total'] for n, c in per.items()}
            if max(der.values()) - min(der.values()) > 1.0:
                rows_[uid] = dict(DER_percent=der, scored_seconds=per['R (-R draw)'][uid]['total'] / 100,
                                  active_frames_per_head={n: runs[k]['outputs'][uid]['active_frames_per_head'] for n, k in keys.items()})
        unstable[split] = dict(pooled_DER_all_four_draws=[runs[k]['raw']['DER_percent'] for k in keys.values()],
                               meetings_with_spread_over_1_point=rows_)
    draws = dict(draws, per_meeting_instability=unstable,
                 note='Same SoX command without -R (clock-seeded TPDF dither), installation A, S = 5; registered diagnostic, none selected.')
    effect = {}
    for split in ('test', 'dev'):
        v = {b: runs[f'A/run-{split}-S{b}']['raw'] for b in (4, 5, 8) if f'A/run-{split}-S{b}' in runs}
        effect[split] = {f'S{b}': dict(DER=r['DER_percent'], miss=r['miss_percent'], false_alarm=r['false_alarm_percent'],
                                       confusion=r['confusion_percent']) for b, r in v.items()}
    pf = measured.get('paper_faithful_S5', {})
    complete = bool(ab_ok and pcm_x and kaldi and tree['files_differing_from_A_tree'] == [] and
                    all(runs.get(f'{s}/run-{sp}-S{b}', {}).get('recordings') == (16 if sp == 'test' else 18)
                        for s in ('A', 'B') for sp in ('test', 'dev') for b in (4, 5, 8)))
    commands = {
        'driver': 'cd /home/yereum/proj/multi-speaker/own/baseline && setsid nohup nice -n 10 bash recipes/lseend_paperfaithful_20261202.sh '
                  '> .artifacts/logs/lseend-paperfaithful-20261202-driver.log 2>&1 < /dev/null &',
        'tree_B': '.artifacts/env/lseend/bin/python -I -B recipes/lseend_paperfaithful_20261202.py tree --dest .artifacts/outputs/lseend-paperfaithful-20261202/B/tree',
        'prepare_A': '.artifacts/env/lseend/bin/python -I -B recipes/lseend_paperfaithful_20261202.py prepare --split {test|dev} '
                     '--dest .artifacts/outputs/lseend-paperfaithful-20261202/A/data-{split} --tree .artifacts/src/lseend/LS-EEND --diagnostics',
        'prepare_B': '.artifacts/env/lseend-copyinstall-20261130/bin/python -I -B recipes/lseend_paperfaithful_20261202.py prepare --split {test|dev} '
                     '--dest .artifacts/outputs/lseend-paperfaithful-20261202/B/data-{split} --tree .artifacts/outputs/lseend-paperfaithful-20261202/B/tree/LS-EEND',
        'infer_A': '.artifacts/env/lseend/bin/python -I -B recipes/lseend_paperfaithful_20261202.py infer --data .../A/data-{split} --bound {5|4|8} '
                   '--run .../A/run-{split}-S{bound} --tree .artifacts/src/lseend/LS-EEND --overlay .artifacts/env/lseend-lightning-overlay',
        'infer_B': '.artifacts/env/lseend-copyinstall-20261130/bin/python -I -B recipes/lseend_paperfaithful_20261202.py infer --data .../B/data-{split} '
                   '--bound {5|4|8} --run .../B/run-{split}-S{bound} --tree .../B/tree/LS-EEND --overlay .artifacts/env/lseend-copyinstall-20261130/lightning-overlay',
        'inner_program': '/usr/bin/time -v <env python> -B <tree>/train_dia_fintun_real.py --configs <run>/evaluation.yaml --test_from_folder <run>/checkpoint '
                         '(cwd <run>; OMP/OPENBLAS/MKL/NUMEXPR threads 1; PYTHONPATH = the Lightning overlay; exact per run in <run>/command.json)',
        'conversion': '.artifacts/tools/sox/usr/bin/sox -R -t wav - -t wav - rate 8000 < <Mix-Headset 16 kHz WAV> > <uid>.wav (LD_LIBRARY_PATH=.artifacts/tools/sox/usr/lib/x86_64-linux-gnu)',
        'collect': '.artifacts/env/lseend/bin/python -I -B recipes/lseend_paperfaithful_20261202.py collect',
        'record': '.artifacts/env/lseend/bin/python -I recipes/lseend_paperfaithful_20261202_record.py'}
    deviations = [
        'Checkpoint loading: patches/lseend-real-checkpoint.patch (decoder key rename, the same rename the official streaming_infer_dia.py:128-129 performs).',
        'Oracle-SAD rows only: patches/lseend-oracle-sad-frames.patch (sad_post_process.py:61 enabled; the released file stops with a shape error).',
        'metrics.py run through gen_ref with collar 0, median 1 (README:35 for AMI) instead of its literal __main__ (collar 50 frames, median 11, author paths).',
        '8 kHz conversion restored from the code lineage (Hitachi make_mixture.py:39), not from an author statement; the authors\' dither draw is unknown.',
        'max_speakers 5 (paper rule) differs from the release AMI YAML (4); the YAML value is reported as OFFICIAL_CONFIG.',
        'Reference: BUT only_words RTTMs (statistically identified; the authors\' files are unpublished).',
        'CPU, single thread (authors used GPUs; device not stated).',
        'A and B share the single SoX 14.4.2 binary available offline (.artifacts/tools/sox, sha256 85af8756...).',
        'ami.ckpt is the released file; it is not shown to be the Table VII model.']
    record = dict(
        model='LS-EEND', created='2026-12-02', track='PAPER-FAITHFUL REPRODUCTION (separate from Strict)',
        registration='PROTOCOL.md "## Registered 2026-12-02 01:59 KST: LS-EEND paper-faithful configuration ..."',
        paper=dict(source='arXiv 2410.06670 v1 (2024-10-09) and v2 (2025-09-08), Table VII "DERs (%) on AMI" (tab:DERs4), identical in v1 and v2; '
                          'v2 bare_jrnl_new.tex:1056-1090', values=dict(eval_raw=20.76, dev_raw=20.97, eval_oracle_sad=16.66, dev_oracle_sad=16.74)),
        configuration=dict(
            paper_faithful=dict(audio='AMI Mix-Headset 16 kHz (Edinburgh, sha-locked manifests), 16 eval (test) / 18 dev meetings, BUT lists 2509d89',
                                reference='BUT AMI-diarization-setup only_words RTTMs -> Kaldi segments/utt2spk (byte-equal to the earlier runs)',
                                resampling='SoX 14.4.2: sox -R -t wav - -t wav - rate 8000 (default rate quality, automatic TPDF dither to 16 bit, fixed seed)',
                                reading='plain 8 kHz PCM16 WAV via official kaldi_data.load_wav -> soundfile float64 in [-1, 1)',
                                features='official logmel23_cummn, STFT 200/80 (FFT 256), splice +-7, subsampling 10',
                                checkpoint='released ami.ckpt sha256 5b1df8f050faabda0432a650567c0e4db9826e54ba7d709677bfe3e62db5a73e',
                                program='README: train_dia_fintun_real.py --configs <ami_infer.yaml + paths> --test_from_folder <ckpt dir>, CPU, 1 thread',
                                max_speakers=5, decision='sigmoid, threshold 0.5, median 1', scoring='metrics.py gen_ref, 10 ms labels, collar 0, overlap scored, pooled',
                                source_commit='adcdde1327bc731cc4e718aa009b8d78317388e5', tree_B=tree),
            official_config=dict(difference='max_speakers 4 (release ami_infer.yaml:48); everything else as paper_faithful'),
            track_b_existing=dict(difference='max_speakers 4 and ffmpeg 6.1.1 aresample=8000:resampler=soxr to s16 (no dither; our choice without basis)')),
        measured=measured,
        soxr_input_readings=soxr,
        max_speakers_effect_on_paper_faithful_input=effect,
        a_vs_b=ab,
        s4_vs_2026_11_29_x_run=summary.get('s4_vs_x_run'),
        clock_seeded_dither_draws_S5=draws,
        scale_diagnostic=scale,
        input_checks=dict(pcm_equal_to_x_run_all_meetings=pcm_x, kaldi_files_equal_to_native_runs=kaldi,
                          A_vs_B_pcm_identical=all(v['pcm_identical'] for v in ab.values()) if ab else None,
                          sox=dict(version=prep['A-test']['sox_version'], binary_sha256=prep['A-test']['sox_binary_sha256'],
                                   libsox_sha256=prep['A-test']['libsox_sha256'])),
        runtime=dict(per_run=timing,
                     note='rtf_end_to_end = wall time of the README test program (features + model + writing preds, one process, 1 thread) / audio '
                          'duration; peak_rss = /usr/bin/time -v maximum resident set size of that process (all meetings of the split, '
                          'decoded one after another).'),
        commands=commands, deviations_from_official=deviations, evidence=evidence_list(),
        verdict=dict(
            implementation_complete=complete,
            implementation_reason=('official code adcdde13 (+ key rename), released checkpoint, README test program and metrics.py, '
                                   'all 16 eval and 18 dev meetings, two separately provisioned installations with identical 8 kHz PCM, '
                                   'preds and DER components' if complete else 'see a_vs_b / input_checks'),
            paper_faithful=complete,
            paper_faithful_reason=('every setting fixed by implementation evidence before the run (PROTOCOL registration 01:59): '
                                   'Mix-Headset, BUT only_words, the lineage SoX conversion of the officially referenced recipe, float '
                                   'reading of the official loader, official features/checkpoint/program/evaluator, max_speakers by the '
                                   'paper rule; residual unknowns (authors\' 8 kHz files and dither draw, Table VII checkpoint identity, '
                                   'max_speakers conflict, unpublished reference files) are disclosed, not resolved'),
            paper_difference_points=dict(eval=pf.get('test', {}).get('abs_difference_points_A', {}).get('raw'),
                                         dev=pf.get('dev', {}).get('abs_difference_points_A', {}).get('raw')),
            within_0_10=dict(eval=(pf.get('test', {}).get('abs_difference_points_A', {}).get('raw') or 99) <= 0.10,
                             dev=(pf.get('dev', {}).get('abs_difference_points_A', {}).get('raw') or 99) <= 0.10),
            strict='MISMATCH',
            strict_note='Strict criteria, tolerances and verdict code unchanged; master_evaluation.csv untouched.'),
        outputs=rel(OUT), csv=rel(CSV))
    EVIDENCE.write_text(json.dumps(record, indent=2, allow_nan=False) + '\n')
    print(json.dumps(record['verdict'], indent=1))
    print(CSV, len(rows), 'rows')


if __name__ == '__main__':
    main()
