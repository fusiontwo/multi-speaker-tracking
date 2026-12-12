"""Re-score EXISTING LS-EEND AMI outputs (no inference, read-only).

Usage (environment A, then B):
  .artifacts/env/lseend/bin/python -I -B tools/lseend_frame_rescore.py test --out evidence/inputs/lseend-frame-rescore-test-primary.json
  LSEEND_OVERLAY=lseend-independent-lightning-overlay .artifacts/env/lseend-independent/bin/python -I -B tools/lseend_frame_rescore.py test \
      --run 'lseend-native-independent-{split}' --out evidence/inputs/lseend-frame-rescore-test-independent.json


Compares, on identical stored logits / posteriors:
  A  released metrics.py protocol  : optimal mapping, reference = 10 ms labels (__getfulllabel__), hyp frame k -> [10k,10k+10)
  B  same optimal-mapping DER      : reference = labels subsampled like the model input (T[::10]), 100 ms frames
  C  official Lightning test_step  : pit_loss_multispk + report_diarization_error (train/utils/loss.py), labels T[::10]
for the raw decisions and for the oracle-SAD decisions (sad_func with sad = max_spk(label[::10])).
"""
import argparse
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

ROOT = (Path(__file__).resolve().parents[1] / '.artifacts').resolve()
import os
sys.path.insert(0, str(ROOT / 'env' / os.environ.get('LSEEND_OVERLAY', 'lseend-lightning-overlay')))  # torchmetrics, imported by the official loss.py
sys.path.insert(0, str(ROOT / 'src/lseend/LS-EEND'))
from train.utils.loss import pit_loss_multispk, report_diarization_error, pad_labels, pad_preds  # official

RATE, SHIFT, SUB, MAX_SPK = 8000, 80, 10, 4  # released AMI inference YAML


def kaldi(folder):
    seg = {}
    for line in (folder / 'segments').read_text().splitlines():
        utt, rec, st, et = line.split()
        seg.setdefault(rec, []).append({'utt': utt, 'st': float(st), 'et': float(et)})
    utt2spk = dict(l.split(None, 1) for l in (folder / 'utt2spk').read_text().splitlines())
    dur = {l.split()[0]: float(l.split()[1]) for l in (folder / 'reco2dur').read_text().splitlines()}
    order = [l.split()[0] for l in (folder / 'wav.scp').read_text().splitlines()]
    return seg, utt2spk, dur, order


def full_label(seg, utt2spk, dur, rec):
    """datasets/feature.py:get_labeledSTFT label logic for the single whole-recording chunk."""
    data_len = int(int(dur[rec] * RATE / SHIFT) / SUB)          # diarization_dataset.py:68-69
    start, end = 0, data_len * SUB
    speakers = np.unique([utt2spk[s['utt']] for s in seg[rec]]).tolist()
    T = np.zeros((end, len(speakers)), dtype=np.int32)
    for s in seg[rec]:
        k = speakers.index(utt2spk[s['utt']])
        sf = np.rint(s['st'] * RATE / SHIFT).astype(int)
        ef = np.rint(s['et'] * RATE / SHIFT).astype(int)
        rs = re = None
        if start <= sf and sf < end:
            rs = sf - start
        if start < ef and ef <= end:
            re = ef - start
        if rs is not None or re is not None:
            T[rs:re, k] = 1
    return T


def counts(ref, hyp):
    """Optimal one-to-one mapping (Hungarian on co-occurrence), then md-eval/pyannote style frame counts."""
    n = max(ref.shape[1], hyp.shape[1])
    r = np.pad(ref, ((0, 0), (0, n - ref.shape[1]))).astype(np.int64)
    h = np.pad(hyp, ((0, 0), (0, n - hyp.shape[1]))).astype(np.int64)
    cooc = r.T @ h
    ri, hi = linear_sum_assignment(-cooc)
    n_map = int(cooc[ri, hi].sum())
    nr, ns = r.sum(1), h.sum(1)
    return dict(total=int(nr.sum()), miss=int(np.maximum(nr - ns, 0).sum()),
                fa=int(np.maximum(ns - nr, 0).sum()), conf=int(np.minimum(nr, ns).sum() - n_map))


def lightning_counts(logits, label_ss):
    """train/oln_tfm_enc_dec_spk_pit_on_the_fly.py:test_step, lines 189-251, for one recording."""
    feats0 = torch.zeros(1)
    labels = [torch.from_numpy(label_ss).float()]
    preds_saved = torch.from_numpy(logits).float()            # == p[:, 1:-1] == p[:, 1:max_spks+1]
    clip_lengths = [preds_saved.shape[0]]
    n_spks = [l.shape[1] for l in labels]
    max_spk = max(n_spks)
    labels = [F.pad(l, (0, max_spk - l.shape[1]), 'constant', 0) for l in labels]
    labels = torch.nn.utils.rnn.pad_sequence(labels, padding_value=0, batch_first=True)
    B, T, max_spk = labels.shape
    frame_index = torch.arange(1, T + 1).to(feats0).unsqueeze(0).unsqueeze(-1)
    labels_index = (frame_index * labels)
    labels_index = labels_index.masked_fill_(labels_index == 0, torch.inf)
    sort_index = torch.argsort(torch.min(labels_index, dim=1)[0], dim=1)
    labels = labels[torch.arange(B).unsqueeze(1), :, sort_index].transpose(-1, -2)
    labels_silence = torch.ones([labels.shape[0], labels.shape[1]]).to(labels) - labels.max(-1)[0]
    labels = torch.cat([labels_silence.unsqueeze(-1), labels], dim=-1)
    labels_nonespk = torch.zeros([B, T, 1]).to(labels)
    labels = torch.cat([labels, labels_nonespk], dim=-1)
    labels = [l[:ilen, :nspk + 2] for l, ilen, nspk in zip(labels, clip_lengths, n_spks)]
    labels_spks = [l[:, 1:-1] for l in labels]
    preds_spks = [preds_saved[:, :nspk] for nspk in n_spks]   # p[:, 1:nspk+1]
    max_nspk = max(n_spks)
    labels_spks_pad = pad_labels(labels_spks, max_nspk)
    preds_spks_pad = pad_preds(preds_spks, max_nspk)
    perm_labels_spks = pit_loss_multispk(preds_spks_pad, labels_spks_pad, n_spks)
    perm_labels = [torch.cat([l[:, 0].unsqueeze(-1), l_perm], dim=-1) for l, l_perm in zip(labels, perm_labels_spks)]
    perm_labels = [torch.cat([l_perm, l[:, -1].unsqueeze(-1)], dim=-1) for l, l_perm in zip(labels, perm_labels)]
    preds_realspk = [preds_saved]
    if preds_realspk[0].shape[1] < MAX_SPK:
        preds_realspk = pad_preds(preds_realspk, MAX_SPK)
    labels_realspk = [l[:, 1:-1] for l in perm_labels]
    if labels_realspk[0].shape[1] < MAX_SPK:
        labels_realspk = pad_preds(labels_realspk, MAX_SPK)
    stats = report_diarization_error(preds_realspk, labels_realspk, label_delay=0)
    return {k: v[0] for k, v in stats.items()}, labels_realspk[0]


def fixed_perm_counts(decision, perm_label):
    """calc_diarization_error counters on binary decisions with an already permuted label (no re-mapping)."""
    d = decision.astype(np.int64)
    l = perm_label.astype(np.int64)
    nr, ns = l.sum(1), d.sum(1)
    n_map = ((l == 1) & (d == 1)).sum(1)
    return dict(total=int(nr.sum()), miss=int(np.maximum(nr - ns, 0).sum()),
                fa=int(np.maximum(ns - nr, 0).sum()), conf=int((np.minimum(nr, ns) - n_map).sum()))


def sad_func(decision, sad, posterior):
    """sad_post_process.py:23-33, verbatim."""
    decision_filter_fa = decision * sad
    zero_indices = (torch.sum(decision_filter_fa, dim=-1) == 0) & (sad.squeeze(dim=-1) == 1)
    max_indices = torch.argmax(posterior[zero_indices], dim=-1)
    decision_modified = decision_filter_fa.clone()
    decision_modified[zero_indices, max_indices] = 1
    return decision_modified


def add(acc, c):
    for k, v in c.items():
        acc[k] = acc.get(k, 0) + v


def rate(c):
    return dict(DER=100 * (c['miss'] + c['fa'] + c['conf']) / c['total'], miss=100 * c['miss'] / c['total'],
                fa=100 * c['fa'] / c['total'], conf=100 * c['conf'] / c['total'], **{'n_' + k: v for k, v in c.items()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('split', choices=['test', 'dev'])
    ap.add_argument('--run', default='lseend-native-{split}')
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--pyannote-check', type=int, default=0, help='also run real pyannote on the N shortest meetings')
    a = ap.parse_args()
    torch.set_num_threads(1)
    run = ROOT / 'outputs' / a.run.format(split=a.split)
    sad_run = ROOT / 'outputs' / (a.run.format(split=a.split) + '-oracle-sad')
    seg, utt2spk, dur, order = kaldi(run)
    acc = {}
    per_rec = {}
    light = {k: [] for k in ('diarization_error', 'speaker_scored', 'speaker_miss', 'speaker_falarm', 'speaker_error')}
    for rec in order:
        T = full_label(seg, utt2spk, dur, rec)
        T_ss = T[::SUB]
        with h5py.File(run / (rec + '.h5'), 'r') as f:
            post = np.array(f['T_hat'])
        logits, = [np.load(p, allow_pickle=False) for p in run.rglob('preds/' + rec + '.npy')]
        assert post.shape == logits.shape == (T_ss.shape[0], MAX_SPK), (rec, post.shape, logits.shape, T_ss.shape)
        dec = (torch.from_numpy(post).float() > 0.5).numpy().astype(np.int64)          # metrics.py:59
        # oracle SAD exactly as sad_post_process.py with label[::subsampling]
        label_t = torch.from_numpy(T).float()[::SUB]
        sad, _ = label_t.max(dim=-1, keepdim=True)
        posterior = torch.from_numpy(post).float()
        decision = torch.where(posterior > 0.5, 1, 0)
        mod = sad_func(decision, sad, posterior).numpy()
        if (sad_run / (rec + '.h5')).is_file():
            with h5py.File(sad_run / (rec + '.h5'), 'r') as f:
                stored = np.array(f['T_hat'])
            assert stored.shape == mod.shape and np.array_equal(stored, mod), rec   # stored official oracle output
        mod = mod.astype(np.int64)
        st, perm_label = lightning_counts(logits, T_ss)
        for k in light:
            light[k].append(st[k])
        perm_label = perm_label.numpy()
        r = {
            'A_raw_ref10ms': counts(T, np.repeat(dec, SUB, axis=0)),
            'B_raw_ref100ms': counts(T_ss, dec),
            'A_sad_ref10ms': counts(T, np.repeat(mod, SUB, axis=0)),
            'B_sad_ref100ms': counts(T_ss, mod),
            'C_sad_lightning_perm_ref100ms': fixed_perm_counts(mod, perm_label),
            'C_raw_lightning_perm_ref100ms': fixed_perm_counts((torch.sigmoid(torch.from_numpy(logits).float()) > 0.5).numpy(), perm_label),
        }
        per_rec[rec] = dict(frames_10ms=int(T.shape[0]), speakers=int(T.shape[1]), lightning=st, **r)
        for k, v in r.items():
            add(acc.setdefault(k, {}), v)
        print(rec, T.shape, {k: round(100 * (v['miss'] + v['fa'] + v['conf']) / v['total'], 3) for k, v in r.items()}, flush=True)
    n = len(order)
    lightning = {k: sum(v) / n for k, v in light.items()}
    lightning['preliminary_DER'] = lightning['diarization_error'] / lightning['speaker_scored']
    summary = {k: rate(v) for k, v in acc.items()}
    result = dict(split=a.split, run=str(run), recordings=n, lightning_test_epoch_end=lightning, summary=summary, per_recording=per_rec)
    if a.pyannote_check:
        from pyannote.core import Segment, Annotation
        from pyannote.metrics.diarization import DiarizationErrorRate
        chk = {}
        for rec in sorted(order, key=lambda x: dur[x])[:a.pyannote_check]:
            T = full_label(seg, utt2spk, dur, rec)
            with h5py.File(run / (rec + '.h5'), 'r') as f:
                post = np.array(f['T_hat'])
            out = {}
            for name, lab, scale in (('ref10ms', T, 1), ('ref100ms', T[::SUB], SUB)):
                metric = DiarizationErrorRate(collar=0, skip_overlap=False)
                label = torch.from_numpy(lab).float()
                Tn, n_spk = label.shape
                frame_idx = torch.arange(1, Tn + 1).unsqueeze(-1)
                label_idx = (frame_idx * label)
                label_idx = label_idx.masked_fill_(label_idx == 0, torch.inf)
                sort_idx = torch.argsort(torch.min(label_idx, dim=0)[0])
                label = label[:, sort_idx]
                reference = Annotation(uri=rec)
                for spkid, frames in enumerate(label.T):
                    frames = F.pad(frames, (1, 1), 'constant')
                    changes, = torch.where(torch.diff(frames, dim=0) != 0)
                    for s, e in zip(changes[::2], changes[1::2]):
                        reference[Segment(s * scale, e * scale)] = str(spkid)
                pred = torch.where(torch.from_numpy(post).float() > 0.5, 1, 0)
                hypothesis = Annotation(uri=rec)
                for spkid, frames in enumerate(pred.T):
                    frames = F.pad(frames, (1, 1), 'constant')
                    changes, = torch.where(torch.diff(frames, dim=0) != 0)
                    for s, e in zip(changes[::2], changes[1::2]):
                        hypothesis[Segment(s * SUB, e * SUB)] = str(spkid)
                res = metric(reference, hypothesis, detailed=True)
                out[name] = {k: float(res[k]) for k in ('total', 'missed detection', 'false alarm', 'confusion')}
            chk[rec] = out
            print('pyannote', rec, out, flush=True)
        result['pyannote_check'] = chk
    a.out.write_text(json.dumps(result, indent=1) + '\n')
    print(json.dumps(dict(lightning=lightning, summary=summary), indent=1))


if __name__ == '__main__':
    main()
