"""One-variable input control: stored logits of the upstream-EEND SoX conversion (sox -R ... rate 8000, stored in
outputs/lseend-upstream-sox-<split>, inference already done earlier) scored exactly like rescore.py R0 / P100 / F100.
Only the 8 kHz conversion differs from the scored run; labels come from the scored run's Kaldi files.
Usage: python -I rescore_input_variant.py OUT.json LOGDIR SANDBOX H5DIR"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import rescore as R  # noqa: E402  (reuses its official_gen_ref / official_test_step / frame_count; argv is shared)
from common import OUT, load_cfg, label_set, sha  # noqa: E402
import numpy as np, torch, h5py  # noqa: E402

OUTJ, H5 = Path(sys.argv[1]), Path(sys.argv[4])
res = {}
for split in ('test', 'dev'):
    run = OUT / f'lseend-native-{split}'; alt = OUT / f'lseend-upstream-sox-{split}'
    cfg = load_cfg(run); ds = label_set(run, cfg)
    hd = H5 / split; hd.mkdir(parents=True, exist_ok=True)
    items, F10, F100, changed, total = [], [], [], 0, 0
    for i in range(len(ds)):
        lab10, uid = ds.__getfulllabel__(i)
        lab10 = lab10.numpy().astype(np.int32)
        logits = np.load(alt / f'{uid}.npy', allow_pickle=False)
        native = np.load(run / R.PRED_SUB / f'{uid}.npy', allow_pickle=False)
        assert logits.shape == native.shape and lab10.shape[0] == 10 * len(logits), (uid, logits.shape, native.shape)
        changed += int(((logits > 0) != (native > 0)).sum()); total += logits.size
        that = 1 / (1 + np.exp(-logits))                      # visualize/gen_h5_output.py:14
        with h5py.File(hd / f'{uid}.h5', 'w') as h:
            h.create_dataset('T_hat', data=that)
        dec = that > 0.5
        items.append((uid, torch.from_numpy(logits), torch.from_numpy(lab10[::10]).float()))
        F10.append(R.frame_count(lab10, np.repeat(dec, 10, axis=0))); F100.append(R.frame_count(lab10[::10], dec))
    res[split] = dict(changed_decisions_vs_scored=changed, decisions=total,
                      R0=R.official_gen_ref(f'sox-{split}-R0', hd, run, 0, 1),
                      P100=R.official_test_step(f'sox-{split}-P100', items, cfg),
                      F10=R.pooled(F10), F100=R.pooled(F100))
    print(split, {k: (v['DER'] if isinstance(v, dict) else v) for k, v in res[split].items()}, flush=True)
OUTJ.write_text(json.dumps(res, indent=1) + '\n')
