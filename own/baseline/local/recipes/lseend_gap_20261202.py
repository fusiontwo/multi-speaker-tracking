"""LS-EEND residual-gap analysis (2026-12-02, LSE stream; CPU only; no new 8 kHz WAV files are written).

Subcommands (run with the lseend env interpreter, -I -B, under `nice -n 10 taskset -c 12-15`):
  pcm      For every eval/dev meeting, convert the sha-locked 16 kHz Mix-Headset file in memory with each SoX variant
           and compare the 8 kHz PCM with the stored paper-faithful WAV (A/data-<split>/<uid>.wav).
  decomp   Per-meeting miss / false alarm / confusion from the stored score.json files (paper-faithful S=5, the three
           clock-seeded dither draws, the soxr S=5 control) and the sensitivity of the pooled DER.
  extent   Evaluated extent per meeting: reco2dur vs WAV length vs reference end; label/hyp frame counts.
"""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor

BASE = Path(__file__).resolve().parents[1]
ROOT = (BASE / '.artifacts').resolve()
PF = ROOT / 'outputs/lseend-paperfaithful-20261202'
OUT = ROOT / 'outputs/lseend-gap-20261202'
NOBLE = ROOT / 'tools/sox/usr/bin/sox'
NOBLE_LIB = ROOT / 'tools/sox/usr/lib/x86_64-linux-gnu'
SRC_BUILDS = {'src-14.4.1': OUT / 'tools/inst-14.4.1/bin/sox', 'src-14.4.2': OUT / 'tools/inst-14.4.2/bin/sox'}
HITACHI = ['-R', '-t', 'wav', '-', '-t', 'wav', '-', 'rate', '8000']          # make_mixture.py:39 (b851eec)
KALDI_RESAMPLE = ['-R', '-t', 'wav', '-', '-c', '1', '-b', '16', '-t', 'wav', '-', 'rate', '8000']  # resample_data_dir.sh + -R


def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def env_for(binary):
    env = {k: os.environ[k] for k in ('PATH', 'HOME', 'LANG') if k in os.environ}
    if Path(binary) == NOBLE:
        env['LD_LIBRARY_PATH'] = str(NOBLE_LIB)
    return env


def roster(split):
    dataset = ROOT / 'data' / ('ami-dev' if split == 'dev' else 'ami')
    rows = [r for r in json.loads((dataset / 'manifest.json').read_text()) if r['channel'] == 'ihm']
    names = (ROOT / 'src/ami/lists' / (split + '.meetings.txt')).read_text().split()
    assert len(rows) == len(names) == (18 if split == 'dev' else 16) and {r['session'] for r in rows} == set(names)
    return dataset, rows


def run_chain(chain, src_path):
    """chain: list of (binary, args); the first stage reads src_path on stdin. Returns (wav bytes, stderr lines)."""
    procs, stderr = [], []
    with open(src_path, 'rb') as src:
        prev = src
        for binary, args in chain:
            p = subprocess.Popen([str(binary)] + args, stdin=prev, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                 env=env_for(binary))
            if prev is not src:
                prev.close()
            prev = p.stdout
            procs.append(p)
        data = prev.read()
        for p in procs:
            p.wait()
            stderr += p.stderr.read().decode(errors='replace').strip().splitlines()
            assert p.returncode == 0, (chain, p.returncode, stderr)
    return data, [s.split('sox WARN ')[-1] for s in stderr]


def compare_one(job):
    import numpy as np
    import soundfile as sf
    split, uid, src_path, src_sha = job
    stored = PF / 'A' / ('data-' + split) / (uid + '.wav')
    ref, rate = sf.read(str(stored), dtype='int16')
    assert rate == 8000
    info = sf.info(src_path)
    out = dict(uid=uid, split=split, source=dict(path=src_path, samplerate=info.samplerate, channels=info.channels,
                                                 subtype=info.subtype, format=info.format, frames=info.frames))
    chains = {
        'noble-hitachi-repeat': [(NOBLE, HITACHI)],
        'noble-kaldi-s5c-chain': [(NOBLE, ['-t', 'wav', '-', '-t', 'wav', '-', 'remix', '1']), (NOBLE, KALDI_RESAMPLE)],
        'src-14.4.2-hitachi': [(SRC_BUILDS['src-14.4.2'], HITACHI)],
        'src-14.4.1-hitachi': [(SRC_BUILDS['src-14.4.1'], HITACHI)],
    }
    for name, chain in chains.items():
        data, warn = run_chain(chain, src_path)
        pcm, r = sf.read(io.BytesIO(data), dtype='int16')
        assert r == 8000
        row = dict(frames=int(len(pcm)), frames_stored=int(len(ref)), warnings=warn,
                   pcm_sha256=sha_bytes(pcm.astype('<i2').tobytes()))
        n = min(len(pcm), len(ref))
        d = pcm[:n].astype(np.int32) - ref[:n].astype(np.int32)
        nz = d != 0
        row.update(identical=bool(len(pcm) == len(ref) and not nz.any()), differing_samples=int(nz.sum()),
                   differing_fraction=float(nz.mean()), max_abs_diff_lsb=int(np.abs(d).max()),
                   rms_diff_lsb=float(np.sqrt(np.mean(d.astype(np.float64) ** 2))),
                   diff_histogram={str(k): int(v) for k, v in zip(*np.unique(np.clip(d, -4, 4), return_counts=True))},
                   signal_rms_lsb=float(np.sqrt(np.mean(ref.astype(np.float64) ** 2))))
        out[name] = row
    return out


def cmd_pcm(args):
    jobs = []
    for split in ('test', 'dev'):
        dataset, rows = roster(split)
        for row in rows:
            jobs.append((split, row['session'], str(dataset / row['file']), row['sha256']))
    versions = {}
    for name, binary in [('noble', NOBLE)] + list(SRC_BUILDS.items()):
        versions[name] = dict(path=str(binary), version=subprocess.run([str(binary), '--version'], env=env_for(binary),
                                                                        capture_output=True, text=True).stdout.strip(),
                              sha256=hashlib.sha256(Path(binary).read_bytes()).hexdigest())
    # effects chain as SoX reports it (-V3), on a 2 s excerpt of the first eval meeting
    chain_report = {}
    for name, binary in [('noble', NOBLE)] + list(SRC_BUILDS.items()):
        p = subprocess.run([str(binary), '-V3', '-R', jobs[0][2], '-t', 'wav', '/dev/null', 'trim', '0', '2', 'rate', '8000'],
                           env=env_for(binary), capture_output=True, text=True)
        chain_report[name] = [l for l in p.stderr.splitlines() if 'effects chain' in l or 'rate' in l.lower()
                              or 'dither' in l.lower()]
    with ProcessPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(compare_one, jobs))
    summary = {}
    for name in ('noble-hitachi-repeat', 'noble-kaldi-s5c-chain', 'src-14.4.2-hitachi', 'src-14.4.1-hitachi'):
        summary[name] = dict(identical_meetings=sum(r[name]['identical'] for r in results), meetings=len(results),
                             total_differing_samples=sum(r[name]['differing_samples'] for r in results),
                             total_samples=sum(r[name]['frames_stored'] for r in results),
                             max_abs_diff_lsb=max(r[name]['max_abs_diff_lsb'] for r in results),
                             mean_rms_diff_lsb=sum(r[name]['rms_diff_lsb'] for r in results) / len(results))
    record = dict(created='2026-12-02', versions=versions, effects_chain_V3=chain_report, summary=summary,
                  per_meeting=results)
    (OUT / 'pcm').mkdir(parents=True, exist_ok=True)
    (OUT / 'pcm/pcm_variants.json').write_text(json.dumps(record, indent=1) + '\n')
    print(json.dumps(dict(versions=versions, chain=chain_report, summary=summary), indent=1))


def cmd_stage(args):
    """Kaldi data dirs for the registered diagnostics D1 (SoX 14.4.1 pipe) and D2 (pipe control); no audio is written."""
    import shlex
    for split in ('test', 'dev'):
        dataset, rows = roster(split)
        src = PF / 'A' / ('data-' + split)
        order = [line.split()[0] for line in (src / 'wav.scp').read_text().splitlines()]
        by_uid = {r['session']: r for r in rows}
        for name in ('D1-sox1441', 'D2-pipe-control'):
            dest = OUT / name / ('data-' + split)
            dest.mkdir(parents=True, exist_ok=False)
            lines = []
            for uid in order:
                if name == 'D1-sox1441':
                    cmd = '%s -R -t wav - -t wav - rate 8000 < %s |' % (shlex.quote(str(SRC_BUILDS['src-14.4.1'])),
                                                                        shlex.quote(str(dataset / by_uid[uid]['file'])))
                else:
                    cmd = 'cat %s |' % shlex.quote(str(src / (uid + '.wav')))
                lines.append('%s %s' % (uid, cmd))
            (dest / 'wav.scp').write_text('\n'.join(lines) + '\n')
            for f in ('segments', 'utt2spk', 'reco2dur'):
                (dest / f).write_bytes((src / f).read_bytes())
            (dest / 'prepare.json').write_text(json.dumps(dict(
                split=split, diagnostic=name, registration='PROTOCOL.md "Registered 2026-12-02 10:15 KST: LS-EEND residual-gap analysis"',
                wav_scp_sha256=hashlib.sha256((dest / 'wav.scp').read_bytes()).hexdigest(),
                kaldi_files_from=str(src)), indent=1) + '\n')
            print('staged', name, split, len(lines))


PAPER = {'test': {'raw': 20.76, 'oracle': 16.66}, 'dev': {'raw': 20.97, 'oracle': 16.74}}
KEYS = ('missed detection', 'false alarm', 'confusion')


def pooled(per, uids):
    tot = {k: sum(per[u][k] for u in uids) for k in KEYS + ('total',)}
    return dict(DER=100 * sum(tot[k] for k in KEYS) / tot['total'], miss=100 * tot['missed detection'] / tot['total'],
                false_alarm=100 * tot['false alarm'] / tot['total'], confusion=100 * tot['confusion'] / tot['total'],
                total_frames=tot['total'], error_frames=sum(tot[k] for k in KEYS))


def load_runs(split):
    runs = {'PF-S5 (sox -R)': PF / 'A' / f'run-{split}-S5', 'S4 (release YAML)': PF / 'A' / f'run-{split}-S4',
            'S8': PF / 'A' / f'run-{split}-S8'}
    for i in (1, 2, 3):
        runs[f'dither-draw{i}-S5'] = PF / 'dither' / f'draw{i}' / f'run-{split}-S5'
    for name in ('D1-sox1441', 'D2-pipe-control'):
        runs[name + '-S5'] = OUT / name / f'run-{split}-S5'
    out = {}
    for name, run in runs.items():
        p = run / 'score.json'
        if p.exists():
            s = json.loads(p.read_text())
            out[name] = dict(raw=s['raw']['per_recording'], oracle=s['oracle_sad']['per_recording'],
                             raw_DER=s['raw']['DER_percent'], oracle_DER=s['oracle_sad']['DER_percent'])
    soxr = json.loads((BASE / f'evidence/inputs/lseend-training-max-{split}.json').read_text())
    out['soxr-S5 (Track B input)'] = dict(raw={r['uid']: r['components']['standard'] for r in soxr['inputs']},
                                          oracle={r['uid']: r['components']['oracle'] for r in soxr['inputs']},
                                          raw_DER=soxr['scores']['standard']['DER_percent'],
                                          oracle_DER=soxr['scores']['oracle']['DER_percent'])
    return out


def cmd_decomp(args):
    import numpy as np
    record = dict(created='2026-12-02', note='per-meeting miss / false alarm / confusion from stored score.json files '
                  '(metrics.py gen_ref, 10 ms, collar 0, median 1); 1 frame = 10 ms', splits={})
    for split in ('test', 'dev'):
        runs = load_runs(split)
        pf = runs['PF-S5 (sox -R)']
        uids = list(pf['raw'])
        per_meeting = {}
        for u in uids:
            c = pf['raw'][u]
            row = dict(ref_speech_s=c['total'] / 100, DER=100 * sum(c[k] for k in KEYS) / c['total'],
                       miss=100 * c['missed detection'] / c['total'], false_alarm=100 * c['false alarm'] / c['total'],
                       confusion=100 * c['confusion'] / c['total'],
                       share_of_pooled_error=sum(c[k] for k in KEYS) / pooled(pf['raw'], uids)['error_frames'])
            row['DER_by_run'] = {n: 100 * sum(r['raw'][u][k] for k in KEYS) / r['raw'][u]['total'] for n, r in runs.items()}
            row['oracle_DER_by_run'] = {n: 100 * sum(r['oracle'][u][k] for k in KEYS) / r['oracle'][u]['total']
                                        for n, r in runs.items()}
            draws = [row['DER_by_run'][n] for n in ('PF-S5 (sox -R)', 'dither-draw1-S5', 'dither-draw2-S5', 'dither-draw3-S5')]
            row['dither_spread_points'] = max(draws) - min(draws)
            # error frames this meeting moves between the four SoX draws (pooled-DER points)
            errs = [sum(runs[n]['raw'][u][k] for k in KEYS) for n in ('PF-S5 (sox -R)', 'dither-draw1-S5',
                                                                       'dither-draw2-S5', 'dither-draw3-S5')]
            row['dither_spread_pooled_points'] = 100 * (max(errs) - min(errs)) / pooled(pf['raw'], uids)['total_frames']
            per_meeting[u] = row
        pooled_by_run = {n: dict(raw=pooled(r['raw'], uids), oracle=pooled(r['oracle'], uids)) for n, r in runs.items()}
        for n, r in runs.items():                                     # consistency with the stored pooled values
            assert abs(pooled_by_run[n]['raw']['DER'] - r['raw_DER']) < 1e-6, (split, n)
        gap = pooled_by_run['PF-S5 (sox -R)']['raw']['DER'] - PAPER[split]['raw']
        total = pooled_by_run['PF-S5 (sox -R)']['raw']['total_frames']
        draws = [pooled_by_run[n]['raw']['DER'] for n in ('PF-S5 (sox -R)', 'dither-draw1-S5', 'dither-draw2-S5',
                                                           'dither-draw3-S5')]
        # leave-one-out over the four SoX input draws: pooled DER without each meeting's draw-to-draw variation
        record['splits'][split] = dict(
            paper=PAPER[split], gap_points=gap, gap_error_frames=gap / 100 * total, gap_seconds=gap / 100 * total / 100,
            pooled_by_run=pooled_by_run,
            raw_minus_oracle=dict(paper=PAPER[split]['raw'] - PAPER[split]['oracle'],
                                  ours={n: v['raw']['DER'] - v['oracle']['DER'] for n, v in pooled_by_run.items()}),
            oracle_gap_points=pooled_by_run['PF-S5 (sox -R)']['oracle']['DER'] - PAPER[split]['oracle'],
            sox_draws=dict(values=draws, mean=float(np.mean(draws)), sd=float(np.std(draws, ddof=1)),
                           min=min(draws), max=max(draws),
                           paper_minus_mean_in_sd=(PAPER[split]['raw'] - float(np.mean(draws))) / float(np.std(draws, ddof=1))),
            meetings_by_dither_spread=sorted(((u, round(v['dither_spread_points'], 3),
                                               round(v['dither_spread_pooled_points'], 3)) for u, v in per_meeting.items()),
                                             key=lambda x: -x[2]),
            per_meeting=per_meeting)
        r = record['splits'][split]
        print(split, 'gap %.3f (%.0f s of error)' % (gap, r['gap_seconds']), 'draws', ['%.3f' % d for d in draws],
              'sd %.3f' % r['sox_draws']['sd'], 'paper at %.1f sd' % r['sox_draws']['paper_minus_mean_in_sd'])
        print('  raw-oracle paper %.2f ours %.2f; oracle gap %.3f' % (r['raw_minus_oracle']['paper'],
              r['raw_minus_oracle']['ours']['PF-S5 (sox -R)'], r['oracle_gap_points']))
        print('  top dither-sensitive meetings (uid, own spread, pooled points):', r['meetings_by_dither_spread'][:5])
        for n, v in pooled_by_run.items():
            print('  %-26s DER %.3f  M %.3f FA %.3f SC %.3f | oracle %.3f' % (n, v['raw']['DER'], v['raw']['miss'],
                  v['raw']['false_alarm'], v['raw']['confusion'], v['oracle']['DER']))
    (OUT / 'decomp').mkdir(parents=True, exist_ok=True)
    (OUT / 'decomp/decomposition.json').write_text(json.dumps(record, indent=1) + '\n')


def cmd_extent(args):
    """Evaluated extent: official KaldiDiarizationDataset truncates each meeting to floor(floor(reco2dur*100)/10)*10
    frames of 10 ms (diarization_dataset.py:66-75). Kaldi wav-to-duration writes reco2dur as a float with the default
    6 significant digits; check whether that rounding (vs our 8-decimal value) would change any evaluated length, and how
    much reference speech lies outside the evaluated extent."""
    import numpy as np
    rec = dict(created='2026-12-02', splits={})
    for split in ('test', 'dev'):
        src = PF / 'A' / ('data-' + split)
        prep = json.loads((src / 'prepare.json').read_text())
        frames8k = {r['uid']: r['frames_8k'] for r in prep['records']}
        frames16k = {r['uid']: r['raw_frames_16k'] for r in prep['records']}
        r2d = {l.split()[0]: l.split()[1] for l in (src / 'reco2dur').read_text().splitlines()}
        segs = {}
        for l in (src / 'segments').read_text().splitlines():
            utt, uid, st, et = l.split()
            segs.setdefault(uid, []).append((float(st), float(et)))
        rows = {}
        for uid, text in r2d.items():
            dur = float(text)
            kaldi6 = float('%.6g' % dur)
            n = lambda d: int(int(d * 8000 / 80) / 10) * 10
            last_end = max(e for _, e in segs[uid])
            ev = n(dur)
            outside = sum(max(0.0, e - max(s, ev / 100)) for s, e in segs[uid] if e > ev / 100)
            rows[uid] = dict(reco2dur=text, wav_8k_seconds=frames8k[uid] / 8000, wav_16k_seconds=frames16k[uid] / 16000,
                             kaldi_6_significant=kaldi6, evaluated_frames=ev, evaluated_frames_kaldi6=n(kaldi6),
                             evaluated_frames_16k=n(frames16k[uid] / 16000), last_reference_end=last_end,
                             reference_speech_outside_extent_s=outside)
        rec['splits'][split] = dict(
            meetings=len(rows),
            reco2dur_equals_8k_length=all(abs(float(v['reco2dur']) - v['wav_8k_seconds']) < 1e-6 for v in rows.values()),
            meetings_where_kaldi6_changes_extent=[u for u, v in rows.items() if v['evaluated_frames_kaldi6'] != v['evaluated_frames']],
            meetings_where_16k_length_changes_extent=[u for u, v in rows.items() if v['evaluated_frames_16k'] != v['evaluated_frames']],
            reference_speech_outside_extent_s=sum(v['reference_speech_outside_extent_s'] for v in rows.values()),
            per_meeting=rows)
        s = rec['splits'][split]
        print(split, {k: v for k, v in s.items() if k != 'per_meeting'})
    (OUT / 'extent').mkdir(parents=True, exist_ok=True)
    (OUT / 'extent/extent.json').write_text(json.dumps(rec, indent=1) + '\n')


def cmd_features(args):
    """Official features (feature.stft + transform logmel23_cummn) of every paper-faithful 8 kHz WAV, hashed per meeting,
    with the librosa found first on sys.path (--librosa-site prepends a directory)."""
    import importlib.util
    if args.librosa_site:
        sys.path.insert(0, str(Path(args.librosa_site).resolve()))
    import numpy as np
    import soundfile as sf
    import librosa
    spec = importlib.util.spec_from_file_location('official_feature', ROOT / 'src/lseend/LS-EEND/datasets/feature.py')
    feature = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(feature)
    out = dict(librosa=librosa.__version__, librosa_file=librosa.__file__, numpy=np.__version__, meetings={})
    for split in ('test', 'dev'):
        src = PF / 'A' / ('data-' + split)
        for line in (src / 'wav.scp').read_text().splitlines():
            uid, path = line.split(None, 1)
            data, rate = sf.read(path)                                  # kaldi_data.load_wav plain-file branch
            Y = feature.stft(data, 200, 80)
            Z = feature.transform(Y, 'logmel23_cummn')
            out['meetings'][uid] = dict(shape=list(Z.shape), dtype=str(Z.dtype),
                                        sha256=hashlib.sha256(np.ascontiguousarray(Z).tobytes()).hexdigest())
            if args.dump == uid:
                np.save(OUT / 'features' / ('%s-librosa-%s.npy' % (uid, librosa.__version__)), Z)
    (OUT / 'features').mkdir(parents=True, exist_ok=True)
    (OUT / 'features' / ('features-librosa-%s.json' % librosa.__version__)).write_text(json.dumps(out, indent=1) + '\n')
    print(librosa.__version__, librosa.__file__, len(out['meetings']))


def cmd_compare(args):
    """Decision-level comparison of the diagnostics with the paper-faithful S=5 logits (same program, same checkpoint)."""
    import numpy as np
    preds = 'outputs/data/onl_allspk_version_10w_ver_204_ch_ver_88/preds'
    runs = {'PF': lambda s: PF / 'A' / f'run-{s}-S5', 'D1': lambda s: OUT / 'D1-sox1441' / f'run-{s}-S5',
            'D2': lambda s: OUT / 'D2-pipe-control' / f'run-{s}-S5'}
    pairs = [('D2', 'PF'), ('D1', 'D2'), ('D1', 'PF')]
    rec = dict(created='2026-12-02', note='decisions = logit > 0 (= T_hat > 0.5); 100 ms frames x 5 heads', splits={})
    for split in ('test', 'dev'):
        uids = [l.split()[0] for l in (PF / 'A' / f'data-{split}' / 'wav.scp').read_text().splitlines()]
        res = {}
        for a, b in pairs:
            per, tot_changed, tot = {}, 0, 0
            maxdiff = 0.0
            for u in uids:
                x = np.load(runs[a](split) / preds / (u + '.npy'))
                y = np.load(runs[b](split) / preds / (u + '.npy'))
                assert x.shape == y.shape
                ch = int(((x > 0) != (y > 0)).sum())
                md = float(np.abs(x - y).max())
                per[u] = dict(changed_decisions=ch, decisions=int(x.size), max_abs_logit_difference=md)
                tot_changed += ch
                tot += x.size
                maxdiff = max(maxdiff, md)
            res[f'{a}_vs_{b}'] = dict(changed_decisions=tot_changed, decisions=tot, max_abs_logit_difference=maxdiff,
                                      per_meeting=per)
            print(split, a, 'vs', b, tot_changed, '/', tot, 'max|dlogit| %.4g' % maxdiff)
        rec['splits'][split] = res
    (OUT / 'decomp/decisions.json').write_text(json.dumps(rec, indent=1) + '\n')


def cmd_dither(args):
    """Size of the PCM change caused by one clock-seeded dither draw (stored dither/draw1 WAVs) vs the -R files, for
    comparison with the SoX 14.4.1 vs 14.4.2 difference."""
    import numpy as np
    import soundfile as sf
    rec = {}
    for split in ('test', 'dev'):
        for line in (PF / 'A' / f'data-{split}' / 'wav.scp').read_text().splitlines():
            uid, path = line.split(None, 1)
            a, _ = sf.read(path, dtype='int16')
            b, _ = sf.read(str(PF / 'dither/draw1' / f'data-{split}' / (uid + '.wav')), dtype='int16')
            d = a.astype(np.int32) - b.astype(np.int32)
            rec[uid] = dict(differing_fraction=float((d != 0).mean()), rms_diff_lsb=float(np.sqrt(np.mean(d.astype(float) ** 2))),
                            max_abs_diff_lsb=int(np.abs(d).max()))
    pcm = json.loads((OUT / 'pcm/pcm_variants.json').read_text())
    v141 = {r['uid']: r['src-14.4.1-hitachi'] for r in pcm['per_meeting']}
    out = dict(note='draw1 (clock-seeded TPDF dither) minus -R, vs SoX 14.4.1 minus 14.4.2 (both -R)', per_meeting={
        u: dict(dither_draw1=v, sox1441=dict(differing_fraction=v141[u]['differing_fraction'], rms_diff_lsb=v141[u]['rms_diff_lsb'],
                                            max_abs_diff_lsb=v141[u]['max_abs_diff_lsb'])) for u, v in rec.items()})
    out['mean_rms_diff_lsb'] = dict(dither_draw1=float(np.mean([v['rms_diff_lsb'] for v in rec.values()])),
                                    sox1441=float(np.mean([v141[u]['rms_diff_lsb'] for u in rec])))
    (OUT / 'pcm/dither_vs_sox1441.json').write_text(json.dumps(out, indent=1) + '\n')
    print(out['mean_rms_diff_lsb'])
    for u, v in out['per_meeting'].items():
        print(u, round(v['dither_draw1']['rms_diff_lsb'], 3), round(v['sox1441']['rms_diff_lsb'], 3))


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest='cmd', required=True)
    for name in ('pcm', 'stage', 'decomp', 'extent', 'compare', 'dither'):
        sub.add_parser(name)
    f = sub.add_parser('features')
    f.add_argument('--librosa-site', default=None)
    f.add_argument('--dump', default=None)
    args = parser.parse_args()
    {'pcm': cmd_pcm, 'stage': cmd_stage, 'decomp': cmd_decomp, 'extent': cmd_extent,
     'features': cmd_features, 'compare': cmd_compare, 'dither': cmd_dither}[args.cmd](args)


if __name__ == '__main__':
    main()
