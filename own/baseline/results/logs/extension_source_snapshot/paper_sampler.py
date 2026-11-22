"""Qualified ArrayDPS Appendix C.2 reconstruction on the official model/FCP.

The paper has contradictory branches and terminal notation. The resolutions
below are explicit, fixed before inference, and must not be called an exact
author implementation. Released numerical FCP stabilizers are retained.
"""
import math
import torch


RESOLUTIONS = {
    'filter_branch': 'Appendix C.2 prose: IVA filters for zero-based i<=100; printed Algorithm2 reverses this branch',
    'reference_branch': 'Algorithm2 i<=200, no released-code SNR gate',
    'second_score_index': 'Algorithm1 second Heun score uses i+1',
    'terminal_step': 'Skip second score when sigma[i+1]==0 (EDM); printed sigma[i]!=0 would divide by zero',
    'schedule': 'Eq55 sigma[N-1]=1e-6 and sigma[N]=0; AppendixC.3 sigma[N]=tau_min conflicts',
    'noise_argument': 'Use actual churned sigma for first denoiser/score as in EDM and official code; Algorithm2 notation only says sigma_i',
    'churn': 'Eq56 Schurn/N=30/400; original helper divides by401 schedule entries',
    'warm_source': 'Algorithm1 raw reference-channel IVA mean, no .057 standard-deviation normalization',
    'guidance': 'Eqs57/58 normalize array and reference gradients independently, over all sources and samples',
    'zero_gradient': 'Define normalized zero gradient as zero; undefined in printed equation',
    'FCP': 'Retain released FCP:13total taps,current+12past;ridge.002;inverse-power extra1e-6;not all specified in paper',
    'selection': 'One fixed trial, no GT-SDR retry or best-of-five selection',
}


def normalized_guidance(gradient, sigma, xi=2.):
    """Eqs57/58 for a single mixture [K,T], with explicit zero extension."""
    if gradient.ndim != 2 or not torch.isfinite(gradient).all():
        raise ValueError('Finite [source,sample] gradient required')
    if not torch.isfinite(torch.as_tensor(sigma)) or sigma <= 0:
        raise ValueError('Positive finite diffusion noise level required')
    norm=torch.linalg.vector_norm(gradient)
    if norm == 0:
        return torch.zeros_like(gradient)
    return gradient * (xi * math.sqrt(gradient.shape[-1]) / (sigma * norm))


def paper_flags(index):
    if index < 0:
        raise ValueError('Nonnegative sampler index required')
    return index <= 100, index <= 200


def sampler_class(upstream):
    class PaperC2Sampler(upstream):
        def get_score_rec_guidance(self, x, y, t_i, step, G_conj=None):
            if y.shape[0]!=1:
                raise ValueError('Qualified C.2 profile currently validates one mixture per call')
            x=x.detach().requires_grad_(True)
            estimate=self.diff_params.denoiser(x,self.model,t_i.unsqueeze(-1))
            sources=estimate.reshape(1,self.n_spks,-1)
            _,images=self.spatialization(sources,y,G_conj)
            array_loss=(images.sum(1)-y).square().sum()
            reference_active=paper_flags(step)[1]
            array_gradient=torch.autograd.grad(array_loss,x,retain_graph=reference_active)[0]
            guidance=normalized_guidance(array_gradient,t_i,self.xi)
            if reference_active:
                reference_loss=(sources.sum(1)-y[:,0]).square().sum()
                reference_gradient=torch.autograd.grad(reference_loss,x)[0]
                guidance=guidance+self.ref_loss_weight*normalized_guidance(reference_gradient,t_i,self.xi)
            score=(estimate.detach()-x.detach())/t_i.square()-guidance
            if not torch.isfinite(score).all():
                raise FloatingPointError(f'Nonfinite posterior at step{step}; no output repair')
            return score.detach()

        def separate(self,y,n_spk,device):
            from tqdm import tqdm
            if self.nb_steps!=400 or self.order!=2 or self.warm_initialization_rescale:
                raise ValueError('C.2 profile needs400Heun steps and unnormalized IVA initialization')
            self.y=y
            schedule=self.diff_params.create_schedule(400).to(device)
            with torch.no_grad():
                x,iva=self.iva_initialize(y,schedule[0])
                x=x.reshape(n_spk,-1)
                filters,_=self.spatialization(iva,y)
            self.execution_counts=dict(first_scores=0,second_scores=0,iva_filter_scores=0,reference_scores=0)
            def score(value,noise,index):
                use_iva,use_ref=paper_flags(index)
                self.execution_counts['iva_filter_scores']+=int(use_iva)
                self.execution_counts['reference_scores']+=int(use_ref)
                return self.get_score_rec_guidance(value,y,noise,index,filters if use_iva else None)
            for i in tqdm(range(400)):
                sigma=schedule[i]
                gamma=min(self.diff_params.Schurn/400,math.sqrt(2)-1) if 0<=sigma<=50 else 0.
                sigma_hat=sigma*(1+gamma)
                x_hat=x+torch.sqrt(sigma_hat.square()-sigma.square())*torch.randn_like(x)*self.diff_params.Snoise
                d=-sigma_hat*score(x_hat,sigma_hat,i)
                self.execution_counts['first_scores']+=1
                h=schedule[i+1]-sigma_hat
                proposal=x_hat+h*d
                if schedule[i+1]!=0:
                    d_prime=-schedule[i+1]*score(proposal,schedule[i+1],i+1)
                    self.execution_counts['second_scores']+=1
                    x=x_hat+h*.5*(d+d_prime)
                else:
                    x=proposal
            return x.detach().reshape(1,n_spk,-1)
    return PaperC2Sampler
