"""Run B independent ArrayDPS trials along dim 0 of the unmodified official sampler.

The official file src/sampler_spatial_v1_reverb_iva_8kHz.py is imported as is (its SHA-256 is checked) and
its `separate` loop is executed verbatim.  Only the operations that assume one trial per call are redirected:

  release 750ac2b / benchmark copy (arraydps-equations)     redirected to
  --------------------------------------------------------  ----------------------------------------------------
  185,188,191 / 169,172,175  torch.randn(x.shape)  initial   generator of that trial (iva_initialize runs per trial)
  183 / 167                  self.IVA(y)                     once per distinct observation with a batch of one
  216 / 200                  self.spatialization(iva_out,y)  initial FCP filter, once per distinct observation
  234 / 218                  torch.randn(shape)    per step  concatenation of per-trial draws, one generator each
  138 / 130                  linalg.norm / vector_norm       norm of each trial's (n_spk, T) block
  128-132 / -                snr.mean(); `if snr < ...`      one decision per trial (release only)
  134 / -                    autograd.grad(outputs=loss)     loss.sum(): a (bs,) output raises for bs > 1 (release only)

Nothing else in `separate`, FCP.py, IVA.py, sde.py, stft.py or models/unet_wav.py depends on the batch size:
every branch of the loop tests the shared noise schedule or the step index.

kernels='joint'  one model/FCP call for all trials (the fast path).
kernels='split'  the same driver, but each guided score is the official method on one trial's rows.  It isolates
                 the driver logic (random streams, per-trial scaling) from batch-size-dependent kernel rounding.
"""
import hashlib
import inspect
import sys

import torch

KNOWN_SAMPLERS = {
    # official release 750ac2b with the unused FCP_V2 import removed (patches/arraydps-sampler-import.patch)
    'f7241573c687b1819e60208b674d4835fd809220a534e772079efff374386048': 'release',
    # benchmark copy: Appendix C.2 equations 57/58 (patches/arraydps-paper-equations.patch)
    '5c54b3ccb38ada40c9b60bb3a61b9bb59802807fdc56a0a64e59005e8e400a75': 'equations',
}


class _Names:
    """Stands in for one name of the official sampler module; everything not replaced is the real object."""

    def __init__(self, real, **replaced):
        self.__dict__['_real'] = real
        self.__dict__.update(replaced)

    def __getattr__(self, name):
        return getattr(self._real, name)


class _OncePerObservation:
    """Wraps sampler.IVA / sampler.spatialization so that work that depends only on the observation
    is done once per distinct observation with a batch of one, exactly as a single official trial does it."""

    def __init__(self, module):
        self.__dict__['_module'] = module
        self.__dict__['plan'] = None

    def __getattr__(self, name):
        return getattr(self._module, name)


class _IVA(_OncePerObservation):
    def __call__(self, y):
        plan = self.plan
        if plan is None:
            return self._module(y)
        m = plan['observation_of_trial'][plan['trial']]
        assert y.shape[0] == 1 and torch.equal(y[0], plan['observations'][m])
        if m not in plan['iva']:
            plan['iva'][m] = self._module(y)
        return plan['iva'][m]


class _FCP(_OncePerObservation):
    def __call__(self, ref_channel, mixture, G_conj=None):
        plan = self.plan
        if plan is None or not plan['initial_filter_pending']:
            return self._module(ref_channel, mixture, G_conj)
        # official line 216: G_conj, _ = self.spatialization(iva_out, y)
        plan['initial_filter_pending'] = False
        assert G_conj is None and ref_channel.shape[0] == len(plan['observation_of_trial'])
        filters = {m: self._module(plan['iva'][m], plan['observations'][m:m + 1])[0] for m in sorted(plan['iva'])}
        return torch.cat([filters[m] for m in plan['observation_of_trial']]), None


class BatchedTrials:
    """Mixin placed in front of the official Sampler class."""

    _plan = None

    # ------------------------------------------------------------------ public entry
    def separate_trials(self, observations, n_spk, device, seeds, observation_of_trial=None, kernels='joint'):
        """observations: (M, n_ch, T) distinct padded mixtures.  seeds[b] seeds trial b, which separates
        observations[observation_of_trial[b]] (default: every trial uses row 0).
        Returns (B, n_spk, T); row b is what `torch.manual_seed(seeds[b]); separate(observations[m:m+1], ...)`
        returns from the official sampler."""
        assert kernels in ('joint', 'split')
        trials = len(seeds)
        rows = list(observation_of_trial) if observation_of_trial is not None else [0] * trials
        assert len(rows) == trials and set(rows) <= set(range(observations.shape[0]))
        generators = [torch.Generator(device='cpu').manual_seed(int(seed)) for seed in seeds]
        plan = dict(observations=observations, observation_of_trial=rows, generators=generators, n_spk=n_spk,
                    trials=trials, kernels=kernels, trial=None, iva={}, initial_filter_pending=True, gates=[])
        samples = observations.shape[-1]
        real_randn, real_norm = torch.randn, torch.linalg.vector_norm

        def randn(*size, **kwargs):
            shape = tuple(size[0]) if len(size) == 1 and not isinstance(size[0], int) else tuple(size)
            assert not kwargs
            if plan['trial'] is not None:          # inside the per-trial iva_initialize: official lines 185/188/191
                assert shape == (1, n_spk, samples), shape
                return real_randn(shape, generator=generators[plan['trial']])
            assert shape == (trials * n_spk, samples), shape       # official line 234
            return torch.cat([real_randn((n_spk, samples), generator=g) for g in generators])

        def vector_norm(gradient, *args, **kwargs):
            if args or kwargs or gradient.shape[0] != trials * n_spk or plan['trial'] is not None:
                return real_norm(gradient, *args, **kwargs)
            each = torch.stack([real_norm(gradient[b * n_spk:(b + 1) * n_spk]) for b in range(trials)])
            return each.repeat_interleave(n_spk).unsqueeze(1)

        names = _Names(torch, randn=randn, linalg=_Names(torch.linalg, vector_norm=vector_norm))
        module = self._official_module
        saved = module.torch, self.IVA.plan, self.spatialization.plan
        self._plan = self.IVA.plan = self.spatialization.plan = plan
        module.torch = names
        try:
            y = observations[torch.as_tensor(rows, device=observations.device)]
            return self.separate(y, n_spk, device)              # the official loop, unmodified
        finally:
            module.torch, self.IVA.plan, self.spatialization.plan = saved
            self._plan = None
            self.last_gates = plan['gates']

    # ------------------------------------------------------------------ redirected official methods
    def iva_initialize(self, y, sigma):
        plan = self._plan
        if plan is None:
            return super().iva_initialize(y, sigma)
        states, anchors = [], []
        for trial in range(plan['trials']):
            plan['trial'] = trial                               # selects the generator and the cached IVA output
            try:
                x, iva_outs = super().iva_initialize(y[trial:trial + 1], sigma)   # official lines 180-193
            finally:
                plan['trial'] = None
            states.append(x)
            anchors.append(iva_outs)
        return torch.cat(states), torch.cat(anchors)

    def get_score_rec_guidance(self, x, y, t_i, step, G_conj=None):
        plan = self._plan
        if plan is None:
            return super().get_score_rec_guidance(x, y, t_i, step, G_conj)
        n_spk, trials = plan['n_spk'], plan['trials']
        if plan['kernels'] == 'split':
            scores = []
            for b in range(trials):
                plan['trial'] = b
                try:
                    rows = x[b * n_spk:(b + 1) * n_spk].detach().clone()
                    scores.append(super().get_score_rec_guidance(
                        rows, y[b:b + 1], t_i, step, None if G_conj is None else G_conj[b:b + 1]))
                finally:
                    plan['trial'] = None
            return torch.cat(scores)
        if self._variant == 'equations':
            # The benchmark method is batch-generic once vector_norm is taken per trial: both losses are
            # sums over independent trials, so their gradients are the per-trial gradients.
            return super().get_score_rec_guidance(x, y, t_i, step, G_conj)
        return self._release_guidance(x, y, t_i, step, G_conj)

    # Official release lines 109-155, copied verbatim except the six lines listed in release_guidance.diff:
    # the SNR gate, the summed loss, and the gradient norm and scale are taken per trial.
    def _release_guidance(self, x, y, t_i, step, G_conj=None):
        # x: bs*n_spk, T
        # Y: bs, n_ch, T
        # bs, n_spk, n_ch, n_freq
        x.requires_grad_()
        x_hat=self.diff_params.denoiser(x, self.model, t_i.unsqueeze(-1))
        
        bs = y.shape[0]
        n_spk = int(x.shape[0] / bs)
        
        anchor_sources = x_hat.reshape(bs, n_spk, -1)
        anchor_mixture = anchor_sources.sum(1)

        _, all_channels_hat = self.spatialization(anchor_sources, y, G_conj)
        den_rec = all_channels_hat.sum(1)

        loss_all_channels = (den_rec - y).square().sum(-1).mean(1) # bs
        loss_ref_channel = (anchor_mixture - y[:, 0, :]).square().sum(-1) # bs
        
        snr = self.spatialization.calc_snr(y[:, 0, :], anchor_mixture) # bs
        gate = (snr < self.ref_loss_snr_threshold) & (step < self.ref_loss_max_step) # bs
        self._plan['gates'].append(gate.tolist())
        loss = torch.where(gate, loss_all_channels + self.ref_loss_weight * loss_ref_channel, loss_all_channels) # bs
        
        rec_grads=torch.autograd.grad(outputs=loss.sum(), inputs=x)

        rec_grads=rec_grads[0]
        
        normguide=torch.stack([torch.linalg.norm(rec_grads[b*n_spk:(b+1)*n_spk]) for b in range(bs)])/x.shape[-1]**0.5 # bs
        
        #normalize scaling
        s=(self.xi/(normguide*t_i+1e-6)).repeat_interleave(n_spk).unsqueeze(1) # bs*n_spk, 1
        
        #optionally apply a treshold to the gradients
        if self.treshold_on_grads>0:
            #pply tresholding to the gradients. It is a dirty trick but helps avoiding bad artifacts 
            rec_grads=torch.clip(rec_grads, min=-self.treshold_on_grads, max=self.treshold_on_grads)
        

        score=(x_hat.detach()-x)/t_i**2

        #apply scaled guidance to the score
        score=score-s*rec_grads
        # score=-s*rec_grads

        return score


def batched(sampler):
    """Return a view of an official sampler instance that also offers separate_trials().
    The instance itself is left untouched: the view shares its model, FCP, IVA and schedule objects."""
    official = type(sampler)
    module = sys.modules[official.__module__]
    digest = hashlib.sha256(open(inspect.getsourcefile(official), 'rb').read()).hexdigest()
    if digest not in KNOWN_SAMPLERS:
        raise ValueError(f'Unaudited sampler source {digest}')
    view = object.__new__(type('Batched' + official.__name__, (BatchedTrials, official), {}))
    view.__dict__.update(sampler.__dict__)
    view._official_module = module
    view._variant = KNOWN_SAMPLERS[digest]
    view.IVA = _IVA(sampler.IVA)
    view.spatialization = _FCP(sampler.spatialization)
    return view
