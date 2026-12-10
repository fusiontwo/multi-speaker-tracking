"""LS-EEND internals test (PROTOCOL.md "Registered 2026-12-02 19:12 KST" (appended 18:57): LS-EEND internals test).

Official model class + released ami.ckpt (registered key rename only) + official val feature path; model.test(..., S + 2) as in
the test step; CPU, 1 thread. Diagnostic only: no DER is computed here.
Run: OMP_NUM_THREADS=1 nice -n 10 taskset -c 12-15 .artifacts/env/lseend/bin/python -I -B recipes/lseend_internals_20261202.py
"""
import json
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
ROOT = (BASE / '.artifacts').resolve()
TREE = ROOT / 'src/lseend/LS-EEND'
PF = ROOT / 'outputs/lseend-paperfaithful-20261202/A'
OUT = ROOT / 'outputs/lseend-errloc-20261202'
CKPT = ROOT / 'models/lseend/ami.ckpt'
S = 5
sys.path.insert(0, str(TREE))
sys.path.insert(0, str(ROOT / 'env/lseend-lightning-overlay'))

import numpy as np                      # noqa: E402
import torch                            # noqa: E402
import hyperpyyaml                      # noqa: E402

torch.set_num_threads(1)


def build():
    from nnet.model.onl_conformer_retention_enc_1dcnn_tfm_retention_enc_linear_non_autoreg_pos_enc_l2norm_emb_loss_mask import \
        OnlineConformerRetentionDADiarization
    with open(TREE / 'conf/spk_onl_conformer_retention_enc_dec_nonautoreg_ami_infer.yaml') as f:
        cfg = hyperpyyaml.load_hyperpyyaml(f)
    model = OnlineConformerRetentionDADiarization(
        n_speakers=cfg['data']['num_speakers'],
        in_size=(2 * cfg['data']['context_recp'] + 1) * cfg['data']['feat']['n_mels'], **cfg['model']['params'])
    state = torch.load(CKPT, map_location='cpu')
    state = {k.replace('dec.attractor_decoder.layers.', 'dec.layers.'): v for k, v in state.items()}   # registered rename
    state = {k[len('model.'):]: v for k, v in state.items()}                                           # LightningModule prefix
    model.load_state_dict(state, strict=True)
    model.eval()
    return model, cfg


def dataset(cfg):
    from datasets.diarization_dataset_on_the_fly import KaldiDiarizationDataset
    d = cfg['data']
    return KaldiDiarizationDataset(
        data_dir=str(PF / 'data-dev'), data_type='val', chunk_size=d['val_chunk_size'], chunk_step=d['val_chunk_step'],
        context_size=d['context_recp'], input_transform=d['feat_type'], frame_size=d['feat']['win_length'],
        frame_shift=d['feat']['hop_length'], subsampling=d['subsampling'], rate=d['feat']['sample_rate'],
        label_delay=d['label_delay'], n_speakers=d['num_speakers'], use_last_samples=d['use_last_samples'],
        shuffle=d['shuffle'])


def run(model, feats):
    with torch.no_grad():
        out, emb, attr = model.test([feats], [feats.shape[0]], S + 2)
    return out[0].numpy(), emb[0].numpy(), attr[0].numpy()


def cos(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def main():
    model, cfg = build()
    ds = dataset(cfg)
    index = {rec: i for i, (rec, *_rest) in enumerate(ds.chunk_indices)}
    res = dict(created='2026-12-02', registration='PROTOCOL.md "Registered 2026-12-02 19:12 KST" (appended 18:57): LS-EEND internals test',
               torch=torch.__version__, threads=torch.get_num_threads(), meetings={})
    feats_keep = {}
    for rec in ('IB4002', 'IB4001'):
        Y, T, r = ds[(index[rec], 0)]
        assert r == rec
        out, emb, attr = run(model, Y)
        stored = np.load(PF / f'run-dev-S5/outputs/data/onl_allspk_version_10w_ver_204_ch_ver_88/preds/{rec}.npy')
        control = dict(bit_identical=bool(np.array_equal(out[:, 1:-1], stored)),
                       max_abs_difference=float(np.abs(out[:, 1:-1] - stored).max()))
        print(rec, 'control', control, flush=True)
        T = T.numpy().astype(bool)                              # (frames, speakers) at 100 ms, official T_ss
        speakers = sorted(set(l.split()[1] for l in (PF / 'data-dev/utt2spk').read_text().splitlines() if l.startswith(rec + '-')))
        act = out > 0
        sil_ref = ~T.any(1)
        heads = dict(active_s=(act.sum(0) / 10).tolist(),
                     silence_head0_agreement_with_reference_silence=float((act[:, 0] == sil_ref).mean()),
                     silence_head0_agreement_with_no_speaker_head_active=float((act[:, 0] == ~act[:, 1:S + 1].any(1)).mean()),
                     termination_head_active_frames=int(act[:, S + 1].sum()),
                     termination_head_max_logit=float(out[:, S + 1].max()))
        # attractors (frames, 7, 256), already L2-normalised by model.test; embeddings (frames, 256) normalised
        W = 300
        win = []
        for w in range(0, attr.shape[0], W):
            a = attr[w:w + W]
            pair = {f'{i}-{j}': float(np.mean(np.sum(a[:, i] * a[:, j], -1))) for i in range(1, 5) for j in range(i + 1, 5)}
            win.append(dict(t_s=[w / 10, (w + len(a)) / 10], head_active_s=(act[w:w + W].sum(0) / 10).tolist(),
                            ref_active_s=(T[w:w + W].sum(0) / 10).tolist(),
                            attractor_cos_1_to_4=pair,
                            mean_cos_speaker_attractors=float(np.mean(list(pair.values()))),
                            cos_attr1_to_silence0=float(np.mean(np.sum(a[:, 1] * a[:, 0], -1)))))
        solo = {s: (T[:, j] & (T.sum(1) == 1)) for j, s in enumerate(speakers)}
        mean_emb = {s: emb[m].mean(0) for s, m in solo.items() if m.any()}
        emb_cos = {f'{a}|{b}': cos(mean_emb[a], mean_emb[b]) for i, a in enumerate(mean_emb) for b in list(mean_emb)[i + 1:]}
        # how well a speaker's solo frames are explained by its own mean embedding vs others (nearest-centroid accuracy)
        cents = np.stack([mean_emb[s] / np.linalg.norm(mean_emb[s]) for s in mean_emb])
        nc = {}
        for k, s in enumerate(mean_emb):
            e = emb[solo[s]]
            nc[s] = float((np.argmax(e @ cents.T, 1) == k).mean())
        res['meetings'][rec] = dict(control=control, frames=int(out.shape[0]), speakers=speakers, heads=heads,
                                    windows_30s=win, solo_mean_embedding_cosine=emb_cos,
                                    solo_nearest_centroid_accuracy=nc)
        print(rec, 'heads', heads, flush=True)
        print('  emb cos', {k: round(v, 3) for k, v in emb_cos.items()}, 'centroid acc', {k: round(v, 3) for k, v in nc.items()})
        for x in win[:4] + win[-2:]:
            print('  ', x['t_s'], 'heads', [round(v) for v in x['head_active_s']], 'attr cos %.3f' % x['mean_cos_speaker_attractors'])
        if rec == 'IB4001':
            feats_keep[rec] = Y
    # look-ahead tests on IB4001's first 300 s
    Y = feats_keep['IB4001'][:3000].clone()
    base, _, _ = run(model, Y)
    t0 = 1500
    Yp = Y.clone()
    g = torch.Generator().manual_seed(0)
    Yp[t0] += torch.randn(Yp.shape[1], generator=g)
    pert, _, _ = run(model, Yp)
    changed = np.where(np.any(base != pert, axis=1))[0]
    feat_test = dict(perturbed_input_frame=t0, first_changed_output_frame=int(changed[0]), look_ahead_frames=int(t0 - changed[0]),
                     frames_before_unchanged_bit_identical=bool(np.array_equal(base[:changed[0]], pert[:changed[0]])))
    print('feature look-ahead', feat_test, flush=True)
    # audio impulse at 150.035 s through the official feature functions (feature.py stft / transform / splice / subsample)
    import soundfile as sf
    from datasets import feature as F
    x, sr = sf.read(str(PF / 'data-dev/IB4001.wav'))
    x = x[:3000 * 800]
    d = cfg['data']

    def feats_of(sig):
        Yst = F.stft(sig, d['feat']['win_length'], d['feat']['hop_length'])
        Z = F.transform(Yst, d['feat_type'])
        Zs = F.splice(Z, d['context_recp'])
        Zss, _ = F.subsample(Zs, np.zeros((Zs.shape[0], 1)), d['subsampling'])
        return torch.from_numpy(Zss).float()

    f0 = feats_of(x)
    assert torch.equal(f0, Y), 'official feature functions must reproduce the dataset features'
    tau = int(round(150.035 * sr))
    xi = x.copy()
    xi[tau] += 0.5
    fi = feats_of(xi)
    feat_changed = np.where(np.any((f0 != fi).numpy(), axis=1))[0]
    o_imp, _, _ = run(model, fi)
    ch = np.where(np.any(base != o_imp, axis=1))[0]
    audio_test = dict(impulse_time_s=tau / sr, first_changed_model_input_frame=int(feat_changed[0]),
                      first_changed_output_frame=int(ch[0]), latency_s=float(tau / sr - ch[0] / 10),
                      expected_first_changed_output_frame=int(np.ceil((tau / sr * 1000 - 982.5) / 100)),
                      frames_before_unchanged_bit_identical=bool(np.array_equal(base[:ch[0]], o_imp[:ch[0]])))
    print('audio look-ahead', audio_test, flush=True)
    res['look_ahead'] = dict(feature_level=feat_test, audio_level=audio_test,
                             paper='v2 tex:474: kernel 19 / padding 9 -> 9 future frames; latency (1+9) x 0.1 + 7 x 0.01 = 1.07 s')
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'internals.json').write_text(json.dumps(res, indent=1) + '\n')


if __name__ == '__main__':
    main()
