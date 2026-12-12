"""Fit only the azimuth layer on training rooms and replay unseen scenes in the native network."""
import hashlib
from pathlib import Path
import sys
import time

import jax
import jax.numpy as jnp
from flax import nnx
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from phase_fixed_clips import BATCH, PANELS, p, r, summarize

def recorder(graph, rest):
    @jax.jit
    def record(weights, features, geometry):
        model = nnx.merge(graph, weights, rest)
        observed = {}
        logits, distance, elevation, latent = r.forward_logits(model, features, geometry, stages=observed)
        observed.update(classifier_input=latent, logits=logits)
        return observed, distance, elevation
    return record


def phase_direction(features, coords):
    """Sum pairwise GCC-PHAT at far-field delays using the phase in the original model inputs."""
    mag, phase = np.split(features, 2, axis=-1)
    left, right = np.triu_indices(coords.shape[1], k=1)
    azimuth, elevation = np.meshgrid(np.arange(-180,180,5), np.arange(-90,91,10))
    az, el = np.radians(azimuth.ravel()), np.radians(elevation.ravel())
    directions = np.stack([np.cos(az)*np.cos(el), np.sin(az)*np.cos(el), np.sin(el)], axis=1)
    positions = np.arange(len(left))[:, None]
    predicted = []
    for m, ph, xyz in zip(mag, phase, coords, strict=True):
        complex_bins = m * np.exp(1j*ph)
        cross = (complex_bins[..., left] * complex_bins[..., right].conj()).sum(0)
        cross /= np.maximum(abs(cross), 1e-15)
        lags = np.rint((xyz[right]-xyz[left]) @ directions.T * (4*r.FS/343.)).astype(int)
        correlation = np.fft.irfft(cross.T, n=4*256, axis=-1)
        scores = correlation[positions, lags % correlation.shape[-1]].sum(0)
        predicted.append(azimuth.ravel()[scores.argmax()])
    return np.asarray(predicted)


def fit(x, targets):
    x = x.astype('f8')
    mean = x.mean(0)
    std = x.std(0)
    std[std < 1e-8] = 1.
    design = (x-mean)/std
    center = targets.mean(0)
    coef = np.linalg.solve(design.T@design + 0.01*len(x)*np.eye(x.shape[1]), design.T@(targets-center))
    kernel = coef/std[:, None]
    return kernel, center-mean@kernel


def circular_scores(degrees, truth):
    valid = np.isfinite(truth)
    error = np.abs((degrees[valid]-truth[valid]+180)%360-180)
    return dict(n=len(error), hits10=int((error<=10).sum()), mae=float(error.mean()))


def decisions(logits):
    return np.column_stack([logits[:, :r.NO_AZ].argmax(1), logits.argmax(1)])


def alter_head(weights, kernel, bias):
    repaired = jax.tree.map(lambda x: x, weights)
    params = nnx.to_pure_dict(repaired)
    assert params['dense_azimuth']['kernel'].shape == kernel.shape
    params['dense_azimuth'] = dict(kernel=jnp.asarray(kernel, dtype='f4'), bias=jnp.asarray(bias, dtype='f4'))
    nnx.replace_by_pure_dict(repaired, params)
    return repaired


def run():
    start = time.monotonic()
    assert jax.default_backend() == 'cpu' and r.MIC_LAYOUT == 'repeat'
    scope, template = p.native.setup()
    small = recorder(scope['gd'], scope['rest'])
    cu, mh, _, _ = r.import_official()
    graph, released, rest = nnx.split(cu.load_model(checkpoint_path=r.tb.CKPT,hparams=mh.HParams()),nnx.Param,...)
    trained = dict(healthy=p.PARENT, collapsed=p.PREV/'phase-transfer/arbitrary_array-endpoint.npz')
    models = {k:(small, r.tree_load(path, template)[0]) for k,path in trained.items()}
    models['released'] = recorder(graph, rest), released
    fns = r.make_fns(scope['gd'],scope['rest'],scope['hp'],scope['ut'])
    train, dev = r.Window(), r.Window()
    train.set([371,372,373,374],wait=False)
    dev.shards = {0:r.load_shard(r.VALBANK)}
    dev.keys, dev.counts = [0], [len(dev.shards[0]['length'])]
    files = dict(train=r.train_pool_files(0,96), development=r.val_pool_files(96))
    speakers = {k:sorted({f.parent.parent.name for f in paths}) for k,paths in files.items()}
    assert set(speakers['train']).isdisjoint(speakers['development'])
    pools = {k:r.load_pool(paths,threads=1) for k,paths in files.items()}
    groups = [(f'{split}_{c}',split,c,seed+c) for split,seed in PANELS.items() for c in (4,7)]
    panels, stats, fixed = {}, {}, {}
    samples = {}
    retained = {}
    for name,split,c,seed in groups:
        bank, voices = (train,pools['train']) if split=='train' else (dev,pools['development'])
        count = 1024 if split=='train' else 256
        rng = np.random.default_rng(seed)
        panel = panels[name] = {}
        inputs = hashlib.sha256()
        for index in range(0,count,BATCH):
            b = r.assemble(rng,c,BATCH,bank,voices,label_empty_context=True,label_rir_support=True)
            feature = fns['features'](r.to_device(b))
            feature = np.asarray(feature)
            for inp in (feature, b['mpe'], b['lab'], b['truth']):
                inputs.update(inp.tobytes())
            data = dict(truth=b['truth'], label=b['lab'][:,0])
            if split != 'train':
                data['phase'] = phase_direction(feature,b['mics'])
                if index==0:
                    samples[name] = (feature,b['mpe'])
                    mag,ph = np.split(feature,2,axis=-1)
                    reordered = np.concatenate((mag[...,::-1],ph[...,::-1]),axis=-1)
                    np.testing.assert_array_equal(phase_direction(reordered,b['mics'][:,::-1]+1.),data['phase'])
            for model,(record,w) in models.items():
                observations, _, _ = record(w, feature, b['mpe'])
                data.update({(model,k):np.asarray(v) for k,v in observations.items()})
            for key,value in data.items():
                panel.setdefault(key,[]).append(value)
        panels[name] = {key:np.concatenate(chunks) for key,chunks in panel.items()}
        stats[name] = dict(examples=count,seed=seed,features_geometry_labels_sha256=inputs.hexdigest())
    def training(key):
        return np.concatenate([panels[f'train_{c}'][key] for c in (4,7)])
    labels = training('label')
    angles = training('truth')[:,0]
    active = np.isfinite(angles)
    target = np.column_stack([np.cos(np.deg2rad(angles[active])), np.sin(np.deg2rad(angles[active]))])
    shuffled = np.random.default_rng(20261209).permutation(target)
    probes = {}
    for key in panels['train_4']:
        if not isinstance(key,tuple):
            continue
        model,layer = key
        coef,bias = fit(training(key)[active],np.column_stack([target,shuffled]))
        for name in samples:
            panel = panels[name]
            uv = panel[key].astype('f8')@coef + bias
            estimates = np.rad2deg(np.arctan2(uv[:,1::2], uv[:,::2]))
            retained[f'{name}/{model}/{layer}'] = estimates
            probes.setdefault(model,{}).setdefault(layer,{})[name] = {
                tag:circular_scores(estimates[:,i],panel['truth'][:,0]) for i,tag in enumerate(('fit','shuffled'))}
    for model,(record, w) in models.items():
        layer = (model,'classifier_input')
        native_key = (model,'logits')
        kernel,bias = fit(training(layer), np.eye(38)[labels])
        repaired = alter_head(w,kernel,bias)
        output = fixed[model] = {}
        for name, inputs in samples.items():
            panel = panels[name]
            scores = panel[layer].astype('f8')@kernel + bias
            before, base_dist, base_el = record(w,*inputs)
            after, changed_dist, changed_el = record(repaired,*inputs)
            np.testing.assert_array_equal(before['logits'], panel[native_key][:BATCH])
            np.testing.assert_allclose(after['logits'],scores[:BATCH],atol=4e-5,rtol=3e-5)
            np.testing.assert_array_equal(base_dist,changed_dist)
            np.testing.assert_array_equal(base_el,changed_el)
            for route,values in [('native',panel[native_key]),('replaced',scores)]:
                retained[f'{name}/{model}/{route}_decisions'] = decisions(values).astype('u1')
            output[name] = {route:summarize(decisions(v),panel['truth']) for route,v in
                            [('native',panel[native_key]),('replaced',scores)]}
        if model in trained:
            dest = r.OUT/f'sprint-readout-{model}.npz'
            r.tree_save(dest,repaired)
            assert r.params_digest(r.tree_load(dest,w)) == r.params_digest(repaired)
            output['checkpoint'] = dict(path=str(dest),sha256=p.native.sha(dest))
    raw = {name:circular_scores(panels[name]['phase'],panels[name]['truth'][:,0]) for name in samples}
    for name in samples:
        retained[f'{name}/truth'] = panels[name]['truth'][:,0]
        retained[f'{name}/phase'] = panels[name]['phase']
    predictions = HERE/'phase-room-readout-predictions.npz'
    with r.atomic_output(predictions, 'wb') as stream:
        np.savez_compressed(stream,**retained)
    report = dict(row_sha256=p.native.sha(predictions), released_parameter_sha256=r.params_digest(released),backend='cpu',official_updates=0,inputs=stats,source_checkpoints={k:p.native.sha(v) for k,v in trained.items()},
        released_checkpoint=str(r.tb.CKPT),development_rirs=p.native.sha(r.VALBANK),
        training_rirs={str(i):p.native.sha(r.shard_path(i)) for i in train.keys},speaker_ids=speakers,
        raw_phase=raw,readouts=probes,native_head_replacement=fixed,cpu_seconds=time.monotonic()-start)
    r.write_json(HERE/'phase-room-readout.json',report)
    print({k:{g:(row['native']['full_hits10'],row['replaced']['full_hits10'])
               for g,row in v.items() if g in samples} for k,v in fixed.items()})


if __name__ == '__main__':
    run()
