import json, sys
import numpy as np, soundfile as sf
D = '/home/yereum/speech-official-XyMSS1/data'
rows = json.load(open(f'{D}/nemotron-eval/ali-mhm.json'))
out = {}
for r in rows[:3] + [x for x in rows if x['tail_zero_pad_samples']][:1]:
    srcs = [sf.read(f"{D}/alimeeting/near/{h['source']}", dtype='float64')[0] for h in r['headsets']]
    srcs = [s if s.ndim == 1 else s[:, 0] for s in srcs]
    n = max(len(s) for s in srcs)
    mix = np.zeros(n)
    for s in srcs:
        mix[:len(s)] += s
    mix /= len(srcs)
    stored, sr = sf.read(r['file'], dtype='float64')
    info = sf.info(r['file'])
    m = min(len(stored), n)
    d = np.abs(stored[:m] - mix[:m])
    out[r['session']] = dict(n_headsets=len(srcs), stored_frames=len(stored), mean_frames=n, subtype=info.subtype,
                             max_abs_diff=float(d.max()), max_abs_diff_in_24bit_lsb=float(d.max() * 2**23),
                             src_lengths=[len(s) for s in srcs])
    print(r['session'], out[r['session']])
json.dump(out, open('ali_near_mix_check.json', 'w'), indent=1)
