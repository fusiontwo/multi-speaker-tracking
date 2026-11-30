"""Reviewer: re-derive the SPATEX Track B subset means from the evaluator's own per-batch progress output.

eval.test_epoch shows, after each batch, the batch mean of every metric under its first four letters (tqdm sorts the
keys); for a 4-letter prefix shared by several metrics the LAST metric inserted wins: 'refe' = reference SI-SNRi,
'scal' = SI-SNRi (unprefixed), 'pesq' = pesq_nb, 'n_va' = n_valid_mics, 'delt' = delta_ITD_gccphat_mean, 'loss'.
Batch size 8, 500 scenes -> 62 batches of 8 and one of 4. Scene-weighted mean = sum(n_b * mean_b) / 500 (that is how
test_epoch averages per-sample metrics), loss = unweighted mean of batch means (one value per batch).
"""
import json, re, sys
log = open(sys.argv[1], encoding='utf-8', errors='replace').read().replace('\r', '\n')
rec = json.load(open(sys.argv[2]))
blocks = re.split(r'\nTest: signal_noise_ratio=', log)   # final summary line closes each subset
subsets = ['1_4ch_fixed', '3_var_match', '4_var_unmatch']
pat = re.compile(r'^Test:\s+\d+%\|[^|]*\|\s*(\d+)/(\d+) \[[^\]]*?, (delt=.*)$')
key_of = {'refe': 'reference_scale_invariant_signal_noise_ratio_i', 'scal': 'scale_invariant_signal_noise_ratio_i',
          'pesq': 'pesq_nb', 'n_va': 'n_valid_mics', 'delt': 'delta_ITD_gccphat_mean', 'loss': 'loss'}
out = {}
for subset, block in zip(subsets, blocks[:3]):
    first = {}
    for line in block.split('\n'):
        m = pat.match(line.strip())
        if not m:
            continue
        k, total = int(m.group(1)), int(m.group(2))
        if k == 0 or k in first:
            continue
        vals = dict(re.findall(r'(\w{4})=(-?\d+\.\d{5})(?=,|$|\s|[A-Za-z])', m.group(3)))
        first[k] = vals
    n_b = len(first)
    sizes = [8] * (n_b - 1) + [500 - 8 * (n_b - 1)]
    res = {'batches_seen': n_b, 'batch_total': total, 'last_batch_size': sizes[-1]}
    for short, name in key_of.items():
        have = [k for k in range(1, n_b + 1) if short in first[k]]
        if len(have) != n_b:
            res[name] = {'missing_batches': n_b - len(have)}
            continue
        v = [float(first[k][short]) for k in range(1, n_b + 1)]
        if name == 'loss':
            mean = sum(v) / n_b
        else:
            mean = sum(s * x for s, x in zip(sizes, v)) / 500
        unweighted = sum(v) / n_b
        res[name] = {'rederived_scene_weighted': round(mean, 6), 'batch_unweighted': round(unweighted, 6),
                     'record': rec['metrics'][subset][name],
                     'abs_diff': round(abs(mean - rec['metrics'][subset][name]), 6)}
    out[subset] = res
print(json.dumps(out, indent=1))
