"""SPATEX dITD diagnostic: per-pair GCC-PHAT detail on the released test sets (nothing here changes the official metric).

Mode "model": the official model + official saved-testset loader (as run_testsets), batch 1, --precision amp|fp32 on
--device; per scene the official per-scene metrics (network.metrics on the device, reference-channel SI-SNRi/SNRi as in
reference_channel_paper_metrics without PESQ/STOI).
Mode "wav": no inference; reads stored outputs (--wav_dir/<id>.wav, e.g. the CPU fp32 pact.infer outputs of the independent
check) and the released targets; same per-pair analysis on CPU.
For every valid microphone pair, output (pred) and target (tgt) lags under:
  dev32  official compute_itd_gccphat on the device holding the tensors (cuFFT on CUDA, pocketfft on CPU), float32
  cpu32  official compute_itd_gccphat on CPU float32
  np64 / np32 / sp64  independent numpy (float64 / float32) and scipy.fft float64 re-implementations (same eps value)
  abs64  argmax of |cc| (diagnostic), parabolic sub-sample ITD (diagnostic; the official metric is integer-lag)
plus the relative top-2 margin of the 17 GCC-PHAT values (lags -8..8) and the number of exact ties at the maximum.
"""
import argparse
import json
import os
import sys
import time

OFFICIAL_ROOT = '/home/yereum/speech-official-XyMSS1/src/spatex'
sys.path.insert(0, OFFICIAL_ROOT)
import numpy as np  # noqa: E402
import scipy.fft as sfft  # noqa: E402
import torch  # noqa: E402

TESTSET = '/home/yereum/speech-official-XyMSS1/outputs/spatex-official-20261202/Testset/seg_2s'
CKPT = OFFICIAL_ROOT + '/checkpoints/spatex_variable.pt'
FS = 8000
MS = 8
EPS32 = float(np.finfo(np.float32).eps)


def cc_np(x1, x2, dtype, fftmod):
    x1 = x1.astype(dtype)
    x2 = x2.astype(dtype)
    n = x1.shape[-1] + x2.shape[-1]
    npad = 1 << (n - 1).bit_length()
    r = fftmod.fft(x1, n=npad, axis=-1) * np.conj(fftmod.fft(x2, n=npad, axis=-1))
    r = r / (np.abs(r) + EPS32)
    cc = fftmod.irfft(r[..., :npad // 2 + 1], n=npad, axis=-1)
    return np.concatenate([cc[..., -MS:], cc[..., :MS + 1]], axis=-1)


def cc_torch(x1, x2):
    eps = torch.finfo(x1.dtype).eps
    n = x1.shape[-1] + x2.shape[-1]
    npad = 1 << (n - 1).bit_length()
    r = torch.fft.fft(x1, n=npad, dim=-1) * torch.conj(torch.fft.fft(x2, n=npad, dim=-1))
    r = r / (torch.abs(r) + eps)
    cc = torch.fft.irfft(r, n=npad, dim=-1)
    return torch.cat((cc[..., -MS:], cc[..., :MS + 1]), dim=-1)


def margins(cc):
    s = -np.sort(-cc, axis=-1)
    return ((s[:, 0] - s[:, 1]) / np.abs(s[:, 0])).tolist()


def parabolic_us(cc):
    out = []
    for row in cc:
        k = int(np.argmax(row))
        d = 0.0
        if 0 < k < len(row) - 1:
            a, b, c = row[k - 1], row[k], row[k + 1]
            den = a - 2 * b + c
            d = 0.5 * (a - c) / den if den != 0 else 0.0
        out.append((k - MS + d) / FS * 1e6)
    return out


def pair_analysis(x_dev, valid, compute_itd_gccphat, light=False):
    """x_dev: [M, T] float32 tensor on any device. Returns per-pair dict of lag lists for this side."""
    p1 = [valid[p] for p in range(len(valid)) for q in range(p + 1, len(valid))]
    p2 = [valid[q] for p in range(len(valid)) for q in range(p + 1, len(valid))]
    if not p1:
        return [], [], {}
    a, b = x_dev[p1], x_dev[p2]
    lag = lambda t: [int(round(v * FS / 1e6)) for v in t.detach().double().cpu().tolist()]  # noqa: E731
    ccd = cc_torch(a, b).double().cpu().numpy()
    ac, bc = a.cpu(), b.cpu()
    if light:
        return p1, p2, {'dev32': lag(compute_itd_gccphat(a, b, FS)), 'cpu32': lag(compute_itd_gccphat(ac, bc, FS)),
                        'margin_dev32': margins(ccd), 'exact_ties_dev32': [int(np.sum(r == r.max()) - 1) for r in ccd]}
    an, bn = ac.numpy().astype(np.float64), bc.numpy().astype(np.float64)
    c64 = cc_np(an, bn, np.float64, np.fft)
    res = {
        'dev32': lag(compute_itd_gccphat(a, b, FS)),
        'cpu32': lag(compute_itd_gccphat(ac, bc, FS)),
        'dev32_recomputed': (np.argmax(ccd, -1) - MS).tolist(),
        'np64': (np.argmax(c64, -1) - MS).tolist(),
        'np32': (np.argmax(cc_np(an, bn, np.float32, np.fft), -1) - MS).tolist(),
        'sp64': (np.argmax(cc_np(an, bn, np.float64, sfft), -1) - MS).tolist(),
        'abs64': (np.argmax(np.abs(c64), -1) - MS).tolist(),
        'margin_dev32': margins(ccd),
        'margin_np64': margins(c64),
        'exact_ties_dev32': [int(np.sum(r == r.max()) - 1) for r in ccd],
        'parabolic_us_np64': parabolic_us(c64),
    }
    return p1, p2, res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['model', 'wav'], default='model')
    ap.add_argument('--subset', required=True)
    ap.add_argument('--experiment', default='spatex_variable')
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--precision', choices=['amp', 'fp32'], default='amp')
    ap.add_argument('--stride', type=int, default=1)
    ap.add_argument('--fraction', type=float, default=None)
    ap.add_argument('--threads', type=int, default=2)
    ap.add_argument('--wav_dir', default=None)
    ap.add_argument('--out', required=True)
    ap.add_argument('--light', action='store_true')
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    from src.helpers import utils
    from src.helpers.utils import compute_itd_gccphat
    from src.training import network_TACDeFTAN2 as net
    import src.training.external_baseline_common as ebc
    dev = torch.device(a.device)
    t0 = time.time()
    n = 0
    with open(a.out, 'w') as fh, torch.no_grad():
        if a.mode == 'wav':
            import soundfile as sf
            ids = sorted(f[:-4] for f in os.listdir(a.wav_dir) if f.endswith('.wav'))
            for sid in ids:
                out, sr = sf.read(os.path.join(a.wav_dir, sid + '.wav'), dtype='float32', always_2d=True)
                tgt, sr2 = sf.read(os.path.join(TESTSET, a.subset, 'target', sid + '.wav'), dtype='float32', always_2d=True)
                assert sr == sr2 == FS
                o = torch.from_numpy(out.T.copy())
                g = torch.from_numpy(tgt.T.copy())
                valid = list(range(g.shape[0]))
                row = {'subset': a.subset, 'sample_id': sid, 'n_valid_mics': len(valid), 'source': a.wav_dir,
                       'output_wav_subtype': sf.info(os.path.join(a.wav_dir, sid + '.wav')).subtype}
                pv = [ebc.si_snr(o[0:1], g[0:1])]  # noqa: F841 (official function import check)
                vals = []
                for i in range(len(valid)):
                    for j in range(i + 1, len(valid)):
                        from src.helpers.utils import delta_ITD_gccphat
                        vals.append(float(delta_ITD_gccphat(o[None], g[None], FS, i, j)[0]))
                row['delta_ITD_gccphat_mean'] = float(np.mean(vals)) if vals else 0.0
                p1, p2, pr = pair_analysis(o, valid, compute_itd_gccphat)
                _, _, tg = pair_analysis(g, valid, compute_itd_gccphat)
                row.update({'pairs': [list(x) for x in zip(p1, p2)], 'pred': pr, 'tgt': tg})
                fh.write(json.dumps(row) + '\n')
                n += 1
        else:
            from src.training.dataset import array_agnostic_collate_fn, unpack_batch, model_auxiliary_kwargs
            from src.training.eval import SavedTSETestset, _saved_dataset_kwargs
            from src.training.run_testsets import _saved_test_data
            if a.fraction and dev.type == 'cuda':
                torch.cuda.set_per_process_memory_fraction(a.fraction, dev.index or 0)
            params = utils.Params(os.path.join(OFFICIAL_ROOT, 'experiments', a.experiment, 'config.json'))
            ds = SavedTSETestset(**_saved_dataset_kwargs(
                _saved_test_data(params.test_data, os.path.join(TESTSET, a.subset), 500)))
            model = net.Net(**params.model_params).to(dev)
            utils.load_checkpoint(CKPT, model)
            model.eval()
            for i in range(0, len(ds), a.stride):
                batch = array_agnostic_collate_fn([ds[i]])
                mixed, gt, enrollment, azim_vec, mic_mask, mic_xyz, metadata = unpack_batch(batch, dev)
                aux = model_auxiliary_kwargs(batch, dev)
                with torch.autocast(dev.type, dtype=torch.float16,
                                    enabled=(a.precision == 'amp' and dev.type == 'cuda')):
                    output, loss = model(mixed, gt, enrollment, azim_vec, mic_mask=mic_mask, mic_xyz=mic_xyz, **aux)
                m = net.metrics(mixed, output, gt, mic_mask=mic_mask, mic_xyz=mic_xyz, metadata=metadata)
                pred_c, tgt_c, mix_c = output[:, 0].float().cpu(), gt[:, 0].float().cpu(), mixed[:, 0].float().cpu()
                e = ebc.si_snr(pred_c, tgt_c)
                ref_si = float((e - ebc.si_snr(mix_c, tgt_c)).item())
                valid = torch.nonzero(mic_mask[0] > 0.5, as_tuple=False).flatten().tolist()
                p1, p2, pr = pair_analysis(output[0].float(), valid, compute_itd_gccphat, a.light)
                _, _, tg = pair_analysis(gt[0].float(), valid, compute_itd_gccphat, a.light)
                row = {'subset': a.subset, 'index': i, 'sample_id': metadata[0].get('sample_id', '%06d' % i),
                       'n_valid_mics': len(valid), 'device': str(dev), 'precision': a.precision,
                       'delta_ITD_gccphat_mean': float(m['delta_ITD_gccphat_mean'][0]),
                       'delta_IPD_mean': float(m['delta_IPD_mean'][0]), 'delta_ILD_mean': float(m['delta_ILD_mean'][0]),
                       'reference_scale_invariant_signal_noise_ratio_i': ref_si,
                       'pairs': [list(x) for x in zip(p1, p2)], 'pred': pr, 'tgt': tg}
                fh.write(json.dumps(row) + '\n')
                n += 1
    print(json.dumps({'mode': a.mode, 'subset': a.subset, 'device': str(dev), 'precision': a.precision, 'scenes': n,
                      'wall_s': round(time.time() - t0, 1),
                      'peak_MiB': (torch.cuda.max_memory_allocated() / 2 ** 20) if dev.type == 'cuda' else None}))


if __name__ == '__main__':
    main()
