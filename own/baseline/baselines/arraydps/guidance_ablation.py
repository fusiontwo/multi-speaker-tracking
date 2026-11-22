"""Single-mechanism ablation: independent instead of shared guidance norms.

Every other operation follows the paper-four-parameter profile's released
sampler, including the SNR gate, step indices, IVA rescaling and1e-6 numerical
denominator. Shared coordinatewise clipping attenuation is computed from
the original combined gradient and applied after the changed normalization.
This is an ablation, not the paper's complete Algorithm2.
"""
import torch


def code_scaled(gradient,sigma,xi):
    return gradient*(xi/(torch.linalg.vector_norm(gradient)/gradient.shape[-1]**.5*sigma+1e-6))


def sampler_class(upstream):
    class IndependentGuidanceSampler(upstream):
        def get_score_rec_guidance(self,x,y,t_i,step,G_conj=None):
            if y.shape[0]!=1:
                raise ValueError('Validated single-mixture profile required')
            x.requires_grad_()
            denoised=self.diff_params.denoiser(x,self.model,t_i.unsqueeze(-1))
            sources=denoised.reshape(1,self.n_spks,-1)
            _,images=self.spatialization(sources,y,G_conj)
            array_loss=(images.sum(1)-y).square().sum(-1).mean(1)
            reference_loss=(sources.sum(1)-y[:,0]).square().sum(-1)
            snr=self.spatialization.calc_snr(y[:,0],sources.sum(1)).mean()
            active=bool(snr<self.ref_loss_snr_threshold and step<self.ref_loss_max_step)
            array_gradient=torch.autograd.grad(array_loss,x,retain_graph=active)[0]
            guidance=code_scaled(array_gradient,t_i,self.xi)
            combined=array_gradient
            if active:
                reference_gradient=torch.autograd.grad(reference_loss,x)[0]
                guidance=guidance+self.ref_loss_weight*code_scaled(reference_gradient,t_i,self.xi)
                combined=combined+self.ref_loss_weight*reference_gradient
            if self.treshold_on_grads>0:
                # Preserve the *same* original shared clipping attenuation.
                # Moving clipping inside the sum would change another rule.
                threshold=self.treshold_on_grads
                attenuation=threshold/combined.abs().clamp_min(threshold)
                guidance=guidance*attenuation
            return (denoised.detach()-x)/t_i**2-guidance
    return IndependentGuidanceSampler
