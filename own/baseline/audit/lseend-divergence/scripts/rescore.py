"""Controlled CPU re-scoring of the STORED LS-EEND AMI outputs (no inference). One variable at a time.

Official code paths used unchanged:
  metrics.gen_ref                       (released scorer; only its label loader is LabelOnly, see common.py)
  train.oln_tfm_enc_dec_spk_pit_on_the_fly.SpeakerDiarization.test_step / test_epoch_end
                                        (the Lightning test step that logs test/preliminary_DER; the model
                                         forward is replaced by the stored logits, nothing else)
Own code: frame counting with Hungarian (overlap-maximising) mapping, used to decompose differences.

Usage: python -I rescore.py OUT.json LOGDIR SANDBOX
"""
import contextlib, io, json, os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import OUT, PRED_SUB, load_cfg, label_set, sha, LabelOnly  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import h5py  # noqa: E402
from scipy.optimize import linear_sum_assignment  # noqa: E402
import metrics as M  # noqa: E402  official LS-EEND/metrics.py
from metrics import DiarizationErrorRate  # noqa: E402
from sad_post_process import sad_func  # noqa: E402  official
from train.oln_tfm_enc_dec_spk_pit_on_the_fly import SpeakerDiarization  # noqa: E402  official
from train.utils.loss import pit_loss_multispk  # noqa: E402

M.KaldiDiarizationDataset = LabelOnly   # only the label loader of gen_ref is swapped (audio files expired)
OUTJ, LOGDIR, SANDBOX = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
LOGDIR.mkdir(parents=True, exist_ok=True); SANDBOX.mkdir(parents=True, exist_ok=True)
SUB = 10


# ---------------------------------------------------------------- official scorer (metrics.gen_ref)
def official_gen_ref(name, hyp_dir, kaldi_dir, collar, median, threshold=0.5):
    cfg = load_cfg(kaldi_dir)
    metric = DiarizationErrorRate(collar=collar, skip_overlap=False)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        M.gen_ref(cfg, str(hyp_dir), metric, threshold=threshold, median=median)
    (LOGDIR / f'{name}.log').write_text(buf.getvalue())
    comp = {k: float(v) for k, v in metric.accumulated_.items()}
    return dict(DER=100 * float(abs(metric)), components=comp)


# ---------------------------------------------------------------- official Lightning test step
class FakeModel:
    def __init__(self, logits6):
        self.logits6 = logits6
    def test(self, feats, clip_lengths, n):
        assert n == 6 and self.logits6.shape[0] == clip_lengths[0]
        return [self.logits6], None, None


class FakeLogger:
    def __init__(self): self.metrics = None
    def log_metrics(self, m): self.metrics = m
    def log_hyperparams(self, *a, **k): pass


class FakeSelf:
    """Attributes test_step/test_epoch_end read: model, loss_func1, max_spks, label_delay, hparams, logger, log."""
    def __init__(self, cfg):
        self.hparams = cfg; self.max_spks = cfg['data']['max_speakers']; self.label_delay = cfg['data']['label_delay']
        self.loss_func1 = pit_loss_multispk; self.logger = FakeLogger(); self.model = None
    def log(self, *a, **k): pass


def official_test_step(name, items, cfg):
    """items: list of (uid, speaker logits (T,4) float32 tensor, label (T, nspk) float tensor at the scoring rate)."""
    me = FakeSelf(cfg); outs = []
    cwd = os.getcwd(); os.chdir(SANDBOX)          # test_step np.save()s ./outputs/... relative to cwd
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            for uid, logits4, lab in items:
                T = logits4.shape[0]
                six = torch.cat([torch.zeros(T, 1), logits4, torch.zeros(T, 1)], dim=1)
                me.model = FakeModel(six)
                with torch.no_grad():
                    outs.append(SpeakerDiarization.test_step(me, ([torch.zeros(T, 1)], [lab], (uid,)), 0))
            SpeakerDiarization.test_epoch_end(me, outs)
    finally:
        os.chdir(cwd)
    (LOGDIR / f'{name}.log').write_text(buf.getvalue())
    r = me.logger.metrics
    return dict(DER=100 * r['test/preliminary_DER'], speaker_scored_mean=r['test/speaker_scored'],
                miss_mean=r['test/speaker_miss'], fa_mean=r['test/speaker_falarm'], conf_mean=r['test/speaker_error'],
                recordings=len(items))


# ---------------------------------------------------------------- own frame counter
def frame_count(ref, hyp):
    ref = ref.astype(bool); hyp = hyp.astype(bool)
    co = ref.T.astype(np.int64) @ hyp.astype(np.int64)
    r, c = linear_sum_assignment(-co)
    n_ref, n_sys = ref.sum(1), hyp.sum(1)
    n_map = np.zeros(len(ref), np.int64)
    for i, j in zip(r, c):
        n_map += ref[:, i] & hyp[:, j]
    return dict(miss=int(np.maximum(n_ref - n_sys, 0).sum()), fa=int(np.maximum(n_sys - n_ref, 0).sum()),
                conf=int((np.minimum(n_ref, n_sys) - n_map).sum()), total=int(n_ref.sum()))


def pooled(rows):
    t = {k: sum(r[k] for r in rows) for k in ('miss', 'fa', 'conf', 'total')}
    t['DER'] = 100 * (t['miss'] + t['fa'] + t['conf']) / t['total']
    return t


# ---------------------------------------------------------------- data
def load_split(split):
    run = OUT / f'lseend-native-{split}'
    cfg = load_cfg(run)
    ds = label_set(run, cfg)
    recs = []
    for i in range(len(ds)):
        lab10, uid = ds.__getfulllabel__(i)
        with h5py.File(run / f'{uid}.h5', 'r') as h:
            that = np.array(h['T_hat'])
        logits = np.load(run / PRED_SUB / f'{uid}.npy', allow_pickle=False)
        with h5py.File(OUT / f'lseend-native-{split}-oracle-sad' / f'{uid}.h5', 'r') as h:
            sad_dec = np.array(h['T_hat'])
        assert that.shape == logits.shape == sad_dec.shape and lab10.shape[0] == SUB * that.shape[0]
        recs.append(dict(uid=uid, lab10=lab10.numpy().astype(np.int32), that=that, logits=logits, sad=sad_dec))
    return run, cfg, recs


def main():
    res = {'inputs': {}, 'splits': {}}
    for split in ('test', 'dev'):
        run, cfg, recs = load_split(split)
        sadrun = OUT / f'lseend-native-{split}-oracle-sad'
        indep = OUT / f'lseend-native-independent-{split}'
        S = res['splits'][split] = {}
        # input identity: stored h5 vs logits, primary vs independent installation
        dec_h5 = {r['uid']: r['that'] > 0.5 for r in recs}
        S['threshold_path_mismatch_decisions'] = int(sum(((r['that'] > 0.5) != (r['logits'] > 0)).sum() for r in recs))
        S['independent_h5_identical'] = all(sha(run / f"{r['uid']}.h5") == sha(indep / f"{r['uid']}.h5") for r in recs)
        S['independent_sad_h5_identical'] = all(sha(sadrun / f"{r['uid']}.h5") == sha(OUT / f'lseend-native-independent-{split}-oracle-sad' / f"{r['uid']}.h5") for r in recs)
        S['stored_score_json'] = json.loads((run / 'score.json').read_text())
        S['stored_oracle_score_json'] = {k: v for k, v in json.loads((sadrun / 'score.json').read_text()).items() if k != 'inputs'}
        S['recordings'] = len(recs)
        V = S['variants'] = {}

        # ---- R*: released metrics.py gen_ref on the stored posteriors (10 ms labels, hyp at s*10)
        V['R0_metrics_collar0_median1 (README AMI setting; what our run scored)'] = official_gen_ref(f'{split}-R0', run, run, 0, 1)
        V['R1_metrics_collar50_median11 (literal __main__ of metrics.py: collar=50 hard-coded, median default 11)'] = official_gen_ref(f'{split}-R1', run, run, 50, 11)
        V['R2_metrics_collar0_median11 (median only)'] = official_gen_ref(f'{split}-R2', run, run, 0, 11)
        V['R3_metrics_collar50_median1 (collar only)'] = official_gen_ref(f'{split}-R3', run, run, 50, 1)

        # ---- P*: released Lightning test step (preliminary_DER), stored logits replace the forward pass
        items100 = [(r['uid'], torch.from_numpy(r['logits']), torch.from_numpy(r['lab10'][::SUB]).float()) for r in recs]
        V['P100_test_step_preliminary_DER (100 ms, labels T[::10], PIT-BCE perm over first n_spk outputs)'] = official_test_step(f'{split}-P100', items100, cfg)
        items10 = [(r['uid'], torch.from_numpy(np.repeat(r['logits'], SUB, axis=0)), torch.from_numpy(r['lab10']).float()) for r in recs]
        V['P10_test_step_formula_at_10ms (same official code, hyp repeated x10, full 10 ms labels)'] = official_test_step(f'{split}-P10', items10, cfg)

        # ---- F*: own frame count, Hungarian mapping (isolates resolution from mapping and implementation)
        F10 = [frame_count(r['lab10'], np.repeat(dec_h5[r['uid']], SUB, axis=0)) for r in recs]
        F100 = [frame_count(r['lab10'][::SUB], dec_h5[r['uid']]) for r in recs]
        V['F10_count_10ms_hungarian (should equal R0)'] = pooled(F10)
        V['F100_count_100ms_hungarian (labels T[::10])'] = pooled(F100)
        # diagnostics only (no official basis): sampling phase / hypothesis placement
        F100c = [frame_count(r['lab10'][SUB // 2::SUB][:len(r['that'])], dec_h5[r['uid']][:len(r['lab10'][SUB // 2::SUB])]) for r in recs]
        V['D1_count_100ms_labels_T[5::10] (DIAGNOSTIC: mid-window label sample)'] = pooled(F100c)
        Fc = []
        for r in recs:
            idx = np.minimum((np.arange(len(r['lab10'])) + SUB // 2) // SUB, len(r['that']) - 1)
            Fc.append(frame_count(r['lab10'], dec_h5[r['uid']][idx]))
        V['D2_count_10ms_hyp_frame_i_on_[10i-5,10i+5) (DIAGNOSTIC: centred placement)'] = pooled(Fc)

        # ---- oracle SAD (stored decisions produced with the local sad_post_process.py:61 edit)
        V['S_R0_metrics_collar0_median1 on stored oracle-SAD decisions'] = official_gen_ref(f'{split}-S_R0', sadrun, run, 0, 1)
        V['S_R1_metrics_collar50_median11 on stored oracle-SAD decisions (literal __main__)'] = official_gen_ref(f'{split}-S_R1', sadrun, run, 50, 11)
        sitems = [(r['uid'], torch.from_numpy(np.where(r['sad'] > 0.5, 20.0, -20.0).astype(np.float32)), torch.from_numpy(r['lab10'][::SUB]).float()) for r in recs]
        V['S_P100_test_step_counter on oracle-SAD decisions (the withdrawn 100 ms count)'] = official_test_step(f'{split}-S_P100', sitems, cfg)
        V['S_F10_count_10ms_hungarian'] = pooled([frame_count(r['lab10'], np.repeat(r['sad'] > 0.5, SUB, axis=0)) for r in recs])
        V['S_F100_count_100ms_hungarian'] = pooled([frame_count(r['lab10'][::SUB], r['sad'] > 0.5) for r in recs])
        # recompute the stored SAD decisions from the stored posteriors with official sad_func at 100 ms
        same = all(np.array_equal(sad_func(torch.from_numpy((r['that'] > 0.5).astype(np.int64)), torch.from_numpy(r['lab10'][::SUB]).max(dim=-1, keepdim=True)[0], torch.from_numpy(r['that']).float()).numpy(), r['sad'].astype(np.int64)) for r in recs)
        S['stored_sad_decisions_equal_sad_func_at_100ms'] = bool(same)
        # DIAGNOSTIC (no official basis): SAD applied at 10 ms (posterior repeated x10, 10 ms label SAD), scored at 10 ms
        s10 = []
        for r in recs:
            post10 = torch.from_numpy(np.repeat(r['that'], SUB, axis=0)).float()
            d10 = torch.where(post10 > 0.5, 1, 0)
            sad10 = torch.from_numpy(r['lab10']).max(dim=-1, keepdim=True)[0]
            s10.append(frame_count(r['lab10'], sad_func(d10, sad10, post10).numpy()))
        V['D3_sad_func_at_10ms_scored_10ms (DIAGNOSTIC)'] = pooled(s10)

        # per-recording R0-equivalent (F10) and F100 for the report
        S['per_recording'] = [dict(uid=r['uid'], n_spk=int(r['lab10'].shape[1]), frames100=int(len(r['that'])),
                                   F10_DER=100 * (a['miss'] + a['fa'] + a['conf']) / a['total'],
                                   F100_DER=100 * (b['miss'] + b['fa'] + b['conf']) / b['total'])
                              for r, a, b in zip(recs, F10, F100)]
        for k, v in V.items():
            print(split, f"{v['DER']:.5f}", k, flush=True)
        res['inputs'][split] = dict(run=str(run), oracle_run=str(sadrun), independent=str(indep),
                                    h5_sha256={r['uid']: sha(run / f"{r['uid']}.h5") for r in recs})
    OUTJ.write_text(json.dumps(res, indent=1) + '\n')


if __name__ == '__main__':
    main()
