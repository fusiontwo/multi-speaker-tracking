"""Combine native NSD probabilities differentiably on the source recording clock."""
import torch
from torch import nn
from torch.nn import functional as F

from baselines.mca_dcf_ds.session_nsd import window_starts


class WindowedNSD(nn.Module):
    def __init__(self, model, width=800, hop=100):
        super().__init__()
        self.model = model
        self.width = width
        self.hop = hop

    def forward(self, features, embeddings, prior):
        length = features.shape[-1]
        if prior.shape[-1] != length:
            raise ValueError('NSD feature and prior clocks differ')
        starts = window_starts(length,self.width,self.hop)
        positive,negative = [],[]
        for start in starts:
            end = start+self.width
            logits = self.model(features[...,start:end],embeddings,prior[...,start:end])
            if logits.shape[-1] != self.width:
                raise ValueError('Different native NSD decision clock')
            padding = (start,length-end)
            positive.append(F.pad(F.logsigmoid(logits),padding,value=-torch.inf))
            negative.append(F.pad(F.logsigmoid(-logits),padding,value=-torch.inf))
        # The coverage count cancels in the odds. This remains stable near zero and one.
        return torch.logsumexp(torch.stack(positive),0)-torch.logsumexp(torch.stack(negative),0)
