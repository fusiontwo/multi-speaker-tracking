"""Compare auxiliary and separation gradients on native single-target shared parameters."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[4]
sys.path.insert(0, str(BASE / 'audit/spatex-full-pair-training/direction'))
import common as c
import torch
import torch.nn.functional as F


def sums(wave, aux):
    w2 = sum(float(g.double().square().sum()) for g in wave)
    a2 = sum(float(g.double().square().sum()) for g in aux)
    dot = sum(float((g.double() * a.double()).sum()) for g, a in zip(wave, aux, strict=True))
    assert w2 > 0 and a2 > 0
    return dict(wave_sq=w2, auxiliary_sq=a2, inner_product=dot, total_sq=w2+2*dot+a2,
                waveform_dot_total=w2+dot, cosine=dot/(w2*a2)**0.5)


def evaluate(model, item, row):
    lo = row['crop_start']
    cut = slice(lo, lo+row['crop_samples'])
    batch = item['batch']
    mix = batch['mixture'][..., cut].contiguous()
    images = item['images'][..., cut].contiguous()
    truth = batch['target'][..., cut].contiguous()
    assert c.tensor_hash(mix) == row['crop_sha256'] and torch.equal(truth, images[:1])
    torch.manual_seed(8000)
    z = []
    hook = model.activity_head.register_forward_hook(lambda module, args, out: z.append(out))
    try:
        y, total = model(mix, truth, batch['enrollment'], batch['azim_vec'],
                         mic_mask=batch['mic_mask'], mic_xyz=batch['mic_xyz'])
    finally:
        hook.remove()
    logits, = z
    mask = batch['mic_mask']
    activity = model.act_loss_weight * F.binary_cross_entropy_with_logits(
        logits, model._compute_oracle_activity(truth, mask, logits.shape[-1]))

    def waveform(estimate):
        spatial = c.net.spatial_fidelity_losses(estimate, truth, mask, model.win, model.hop,
            smoothing_frames=model.coherence_smoothing_frames, energy_floor_db=model.spatial_energy_floor_db,
            eps=model.spatial_loss_eps)
        return (c.net.masked_pcm_loss(mix, estimate, truth, mask, model.win, model.hop)
                + model.ipd_loss_weight*spatial['ipd_loss'] + model.coherence_loss_weight*spatial['coherence_loss'])

    acoustic = waveform(y)
    torch.testing.assert_close(acoustic + activity, total, rtol=2e-6, atol=2e-7)
    groups = {key: list(module.parameters()) for key,module in [('encoder',model.encoder),('early_TAC',model.encoder_tac)]}
    shared = groups['encoder'] + groups['early_TAC']
    wave = torch.autograd.grad(acoustic, shared, retain_graph=True)
    aux = torch.autograd.grad(activity, [*shared,next(model.azim_embedding.parameters())], allow_unused=True, retain_graph=True)
    assert aux[-1] is None
    direct = torch.autograd.grad(total, shared)
    aux = [torch.zeros_like(g) if a is None else a for g,a in zip(wave,aux[:-1],strict=True)]
    for native,g,a in zip(direct,wave,aux,strict=True):
        torch.testing.assert_close(native,g+a,rtol=3e-4,atol=1e-5)
    n=len(groups['encoder'])
    result={k:sums(wave[ix],aux[ix]) for k,ix in [('encoder',slice(n)),('early_TAC',slice(n,None)),('union',slice(None))]}
    with torch.no_grad():
        correct,wrong=[float(waveform(ref) + activity) for ref in (truth,images[1:2])]
    assert correct < wrong
    return dict(crop=row['crop_sha256'], total_loss=float(total.detach()), correct_estimate=correct,
                other_estimate=wrong, groups=result)


def main():
    v=torch.tensor([1.,2.])
    assert sums([v],[-2*v])['waveform_dot_total']<0 and torch.dot(v,v+torch.zeros_like(v))>0
    crops=c.read(BASE/'audit/spatex-paired-12step-cpu/scenes.json')['scenes']
    import overlay
    overlay.apply_block_checkpointing()
    model=c.model('hold3').train()
    state={k:v.detach().clone() for k,v in model.state_dict().items()}
    results={}
    folder=HERE/'shared-gradient'
    folder.mkdir(exist_ok=True)
    binding=dict(script=c.sha(Path(__file__)), design=c.sha(HERE/'shared-gradient.md'), weights=c.HOLD)
    for split,key in [('gate','known'),('validation','heldout')]:
        results[key]=[]
        for row in crops[key]:
            receipt=folder/f"{key}-{row['index']}.json"
            if receipt.exists():
                saved=c.read(receipt)
                assert saved['binding']==binding and saved['data']['crop']==row['crop_sha256']
            else:
                model.load_state_dict(state)
                saved=dict(binding=binding,data=evaluate(model,c.scene(split,row['index']),row))
                c.dump(receipt,saved)
            results[key].append(saved['data'])
    counts={k:sum(r['groups']['union']['waveform_dot_total']<0 for r in rows) for k,rows in results.items()}
    c.dump(HERE/'shared-gradient.json',dict(rows=results,reversed=counts,design=c.sha(HERE/'shared-gradient.md'),
        script=c.sha(Path(__file__)),weights=c.HOLD,shared_reversal_supported=counts['heldout']>=3))
if __name__=='__main__':
    main()
