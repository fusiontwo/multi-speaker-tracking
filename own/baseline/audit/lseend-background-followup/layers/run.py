"""Layerwise CPU diagnostic on fixed prefixes of the entire AMI development roster."""
import hashlib
import json
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[2]
sys.path.insert(0, str(BASE / 'recipes'))
import lseend_internals_20261202 as native
import numpy as np
import torch


def unit(a):
    a = np.asarray(a, dtype=np.float64)
    return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)


def probe(x, labels, block):
    y = labels.argmax(1)
    parts = ((np.arange(len(y)) // block) % 2 == 0)
    solo = labels.sum(1) == 1
    counts = [[int((solo & (parts == fold) & (y == k)).sum()) for k in range(labels.shape[1])] for fold in (0, 1)]
    ids = np.flatnonzero(np.min(counts, axis=0) >= 10)
    out = {'eligible_speaker_indices': ids.tolist(), 'solo_counts_by_fold': counts}
    if len(ids) < 2:
        return out
    vect = unit(x)
    accuracies, shifted = [], []
    for fold in (0, 1):
        train = solo & (parts == fold)
        test = solo & (parts != fold) & np.isin(y, ids)
        centroids = unit(np.stack([vect[train & (y == k)].mean(axis=0) for k in ids]))
        pred = ids[np.argmax(vect[test] @ centroids.T, axis=1)]
        truth = y[test]
        shifted_truth = ids[(np.searchsorted(ids, truth) + 1) % len(ids)]
        for actual, collector in ((truth, accuracies), (shifted_truth, shifted)):
            collector.extend(float((pred[actual == k] == k).mean()) for k in ids)
    chance = 1 / len(ids)
    acc = np.mean(accuracies)
    return dict(**out, balanced_accuracy=float(acc), adjusted=float((acc - chance) / (1 - chance)),
                shifted_balanced_accuracy=float(np.mean(shifted)))


def evaluate(uid, index, model, dataset, whole=False):
    feat, lab, recording = dataset[(index, 0)]
    assert recording == uid
    x = feat if whole else feat[:3000]
    labels = lab[:len(x)].numpy().astype(bool)
    hasharr = lambda a: hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
    captures = {'acoustic': x.numpy()}
    encoder = model.enc.encoder
    targets = [('projection',encoder.input_projection), ('projection_norm',encoder.layer_norm)]
    targets += [(f'block_{i+1}', mod) for i, mod in enumerate(encoder.layers)]
    hooks = []
    def hook_for(key):
        def record(module, args, result):
            captures[key] = result[0, :len(x)].detach().numpy().copy()
        return record
    try:
        for name, layer in targets:
            hooks.append(layer.register_forward_hook(hook_for(name)))
        logits, emb, _ = native.run(model, x)
    finally:
        for hook in hooks:
            hook.remove()
    captures.update(speaker_embedding=emb, speaker_posterior=torch.from_numpy(logits[:, 1:-1]).sigmoid().numpy())
    hyp_path = next((native.PF/'run-dev-S5/outputs').rglob('preds/'+uid+'.npy'))
    saved = np.load(hyp_path, allow_pickle=False)
    if not whole:
        saved = saved[:2800]
    test = logits[:len(saved), 1:-1]
    assert test.shape == saved.shape
    same = float(np.mean((saved > 0) == (test > 0)))
    views = {}
    windows = [('whole',len(x),300)] if whole else [('300s',3000,300),('30s',300,30)]
    for duration, nframe, b in windows:
        lab = labels[:nframe]
        y = lab.argmax(1)
        baseline = probe(np.eye(lab.shape[1])[y], lab, b)
        if 'adjusted' in baseline:
            assert baseline['adjusted'] == 1 and baseline['shifted_balanced_accuracy'] == 0
        views[duration] = {'label_control':baseline,'stages':{k:probe(v[:nframe],lab,b) for k,v in captures.items()}}
    return {'stage_names':list(captures),'labels_sha256':hasharr(labels),'features_sha256':hasharr(x.numpy()),
            'source_posterior_file':str(hyp_path),'decisions_equal_fraction':same,
            'max_abs_logit_difference':float(np.max(np.abs(test-saved))), 'views':views}


def main():
    start = time.monotonic()
    model, cfg = native.build()
    ds = native.dataset(cfg)
    roster = {uid:i for i,(uid,*_) in enumerate(ds.chunk_indices)}
    assert len(roster)==18
    whole = sys.argv[1:] == ['--whole']
    if sys.argv[1:] and not whole:
        raise ValueError('Use no flag for prefixes, or --whole')
    outdir = HERE / 'whole' if whole else HERE
    outdir.mkdir(exist_ok=True)
    rows = {}
    ordered = ['IB4001','IB4002', *sorted(set(roster) - {'IB4001','IB4002'})] if whole else sorted(roster)
    for uid in ordered:
        rows[uid] = evaluate(uid, roster[uid], model, ds, whole)
        if whole:
            temp = outdir / (uid + '.tmp')
            temp.write_text(json.dumps(rows[uid], indent=2, allow_nan=False) + '\n')
            temp.replace(outdir / (uid + '.json'))
    results = {}
    for view in (('whole',) if whole else ('300s','30s')):
        stages = rows['IB4002']['stage_names']
        by_stage = {}
        for stage in stages:
            scores = {k:r['views'][view]['stages'][stage]['adjusted'] for k,r in rows.items()
                      if 'adjusted' in r['views'][view]['stages'][stage]}
            peers = [v for k,v in scores.items() if k != 'IB4002']
            ib, control = scores.get('IB4002'),scores.get('IB4001')
            med = float(np.median(peers)) if peers else None
            flag = ib is not None and control is not None and med is not None and control-ib >= .20 and ib < med
            by_stage[stage] = dict(IB4002=ib,IB4001=control,peer_median=med,eligible=len(scores),criterion=flag)
        first = next((a for a,b in zip(stages, stages[1:]) if by_stage[a]['criterion'] and by_stage[b]['criterion']),None)
        results[view] = dict(first_sustained_stage=first, stages=by_stage)
    result = dict(recordings=rows, summaries=results, minimum_interior_agreement=min(r['decisions_equal_fraction'] for r in rows.values()),
                  elapsed_s=time.monotonic()-start,checkpoint_sha256=hashlib.sha256(native.CKPT.read_bytes()).hexdigest(),
                  registration_sha256=hashlib.sha256((HERE/('FULL_SPLIT.md' if whole else 'PROTOCOL.md')).read_bytes()).hexdigest())
    out=outdir/'result.json'
    tmp=out.with_suffix('.tmp')
    tmp.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    tmp.replace(out)


if __name__ == '__main__':
    main()
