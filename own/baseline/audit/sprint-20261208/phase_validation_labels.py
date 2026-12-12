"""Verify Small's silence supervision on original draws, including finite-length RIRs."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]/'recipes'))
import phasecoder_1p5m_retrain_20261202 as r


def main():
    win = r.Window()
    win.shards = {0: r.load_shard(r.VALBANK)}
    win.keys, win.counts = [0], [len(win.shards[0]['length'])]
    pool = r.load_pool(r.val_pool_files(), threads=1)
    rows = []
    for name, esc in [('clean', None), ('noisy', r.load_esc({5}))]:
        for channels in range(3, 9):
            seed = [r.SEED_VAL, channels, int(esc is not None)]
            before, after = (np.random.default_rng(seed) for _ in range(2))
            corrections = 0
            for _ in range(r.CFG['val_per_mics']//128):
                old = r.assemble(before, channels, 128, win, pool, esc)
                fixed = r.assemble(after, channels, 128, win, pool, esc, label_empty_context=True)
                for key in old.keys() - {'keep_s','lab','truth'}:
                    np.testing.assert_array_equal(old[key], fixed[key])
                changed = np.any(old['lab'] != fixed['lab'], axis=1)
                np.testing.assert_array_equal(changed, old['keep_s'].astype(bool) & ~old['spc'].any(axis=1))
                assert np.all(fixed['lab'][changed] == [r.NO_AZ, r.NO_EL, r.NO_DI])
                np.testing.assert_array_equal(old['truth'][~changed], fixed['truth'][~changed])
                assert np.isnan(fixed['truth'][changed]).all()
                corrections += changed.sum()
                del old, fixed
            rows.append(dict(split=name, channels=channels, n=r.CFG['val_per_mics'],
                             silent_direction_labels_before=int(corrections), after=0))
    (HERE/'phase-validation-labels.json').write_text(json.dumps(rows, indent=2)+'\n')


def physical_support(x, h):
    """Independent oracle enumerating all nonzero taps and their reachable dry samples."""
    # The native shard stores float16 filters, including signed zero.
    assert h.dtype == np.float16
    taps = np.flatnonzero(np.any(h.view(np.uint16) & 0x7fff, axis=0))
    assert len(taps)
    start, stop = r.LH - 1, r.LH - 1 + r.FRAME
    lo, hi = start - int(taps[-1]), stop - int(taps[0])
    source = np.flatnonzero(x[lo:hi]) + lo
    left = np.searchsorted(taps, start - source)
    right = np.searchsorted(taps, stop - source)
    return np.any(right > left), lo, hi


def training_tail(files, records):
    import soundfile as sf
    length = int(records['length'][0])
    h = records['rir'][records['off'][0]:records['off'][1]].reshape(8, length)[:3]
    last_tap = int(np.flatnonzero(np.any(h != 0, axis=0))[-1])
    for path in files:
        x, sr = sf.read(path, dtype='int16')
        assert sr == r.FS
        edges = np.flatnonzero(np.diff((x == 0).astype(np.int8), prepend=0, append=0))
        for left, right in zip(edges[::2], edges[1::2], strict=True):
            if left > r.CTX and right-left >= length+r.FRAME:
                break
        else:
            continue
        break
    else:
        raise ValueError('No qualifying silent interval in the training file list')
    output = {}
    # Two adjacent windows straddle the last physical sample of the reverberation tail.
    for mode, offset in [('last_arrival', left + last_tap - 1), ('after_last_arrival', left + last_tap)]:
        speech = x[offset-r.LH+1:offset+r.FRAME]
        first = r.LH - 1 - (length - 1)
        wave = np.stack([np.convolve(speech[first:].astype(np.float64), taps.astype(np.float64), mode='valid')
                         for taps in h])
        assert len(speech) == r.CTX and wave.shape == (3, r.FRAME)
        assert speech.any() and bool(wave.any()) == (mode == 'last_arrival')
        assert r.target_reaches_frame(speech, h) == bool(wave.any())
        output[mode] = dict(offset=int(offset), nonzero=int(np.count_nonzero(wave)),
                            pcm16_convolution_peak=float(np.max(np.abs(wave))))
    return dict(utterance=path.name, audio_sha256=r.tb.sha256(path), rir_row=0, channels=[0,1,2],
                rir_sha256=hashlib.sha256(h.tobytes()).hexdigest(), silent_interval=[int(left),int(right)],
                last_tap=last_tap, windows=output)


def verify_rir_support(check_existing=False):
    report = {}
    for name, files, shard, folds, seed in (
            ('development', r.val_pool_files(), r.VALBANK, {5}, r.SEED_VAL),
            ('training', r.train_pool_files(0, 600), r.shard_path(371), {1, 2, 3, 4}, r.SEED_TRAIN)):
        win = r.Window()
        win.shards = {0: r.load_shard(shard)}
        win.keys, win.counts = [0], [len(win.shards[0]['length'])]
        voices = r.load_pool(files, threads=1)
        result = dict(shard_sha256=r.tb.sha256(shard), rows=0, active_before=0, changed=[])
        for variant, esc in [('clean', None), ('noisy', r.load_esc(folds))]:
            for channels in range(3, 9):
                streams = [np.random.default_rng([seed, channels, int(esc is not None)]) for _ in range(2)]
                for offset in range(0, r.CFG['val_per_mics'], 128):
                    original, fixed = [r.assemble(stream, channels, 128, win, voices, esc, label_empty_context=True,
                                                  label_rir_support=bool(i)) for i, stream in enumerate(streams)]
                    for key in original.keys() - {'lab', 'keep_s', 'truth'}:
                        np.testing.assert_array_equal(original[key], fixed[key])
                    changed = original['keep_s'] != fixed['keep_s']
                    np.testing.assert_array_equal(changed, (fixed['lab'] != original['lab']).any(axis=1))
                    np.testing.assert_array_equal(original['truth'][~changed], fixed['truth'][~changed])
                    for i in np.flatnonzero(original['keep_s']):
                        x, h = original['spc'][i], original['rir'][i]
                        present, lo, hi = physical_support(x, h)
                        assert present == bool(fixed['keep_s'][i])
                        if present:
                            continue
                        assert np.isnan(fixed['truth'][i]).all()
                        np.testing.assert_array_equal(fixed['lab'][i], [r.NO_AZ, r.NO_EL, r.NO_DI])
                        # The PCM and tap indices also establish the result with direct real convolution.
                        active = np.flatnonzero(np.any(h != 0, axis=0))
                        signal = x[lo:hi].astype(np.float64)
                        impulse = h[:, active[0]:active[-1]+1].astype(np.float64)
                        for row in impulse:
                            wave = np.convolve(signal, row, mode='valid')
                            assert len(wave) == r.FRAME and not wave.any()
                        result['changed'].append(dict(variant=variant, channels=channels, index=offset+int(i),
                            lab_before=original['lab'][i].tolist(), lab_after=fixed['lab'][i].tolist(),
                            dry_nonzero=int(np.count_nonzero(x)), admitted_interval=[lo, hi],
                            dry_sha256=hashlib.sha256(x.tobytes()).hexdigest(),
                            rir_sha256=hashlib.sha256(h.tobytes()).hexdigest(), direct_peak=0.0))
                    result['active_before'] += int(original['keep_s'].sum())
                    result['rows'] += len(changed)
        if name == 'training':
            result['natural_tail_control'] = training_tail(files, win.shards[0])
        report[name] = result
    assert {f.parent.parent.name for f in r.train_pool_files(0, 600)}.isdisjoint(
        f.parent.parent.name for f in r.val_pool_files())
    assert [(x['variant'],x['channels'],x['index']) for x in report['development']['changed']] == [('noisy',3,80)]
    out = HERE/'phase-rir-support.json'
    if check_existing:
        assert json.loads(out.read_bytes()) == report
    else:
        out.write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rir-support', action='store_true')
    parser.add_argument('--check-rir-support', action='store_true', help='Regenerate and compare against the saved result')
    args = parser.parse_args()
    if args.rir_support or args.check_rir_support:
        verify_rir_support(args.check_rir_support)
    else:
        main()
