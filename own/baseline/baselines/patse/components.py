"""PATSE v1 Eq. (2)--(14) components; not a trained TIGER/SpatialEncoder substitute."""
import itertools
import torch
from torch import nn

def pair_features(spectra,target_phase):
    """Eq. (5),(6),(8),(9), X [B,M,F,T], TPD [B,P,F].
    Target phases must be provided from verified geometry/DOA; no guessed coordinates.
    Pair order is lexicographic combinations(range(M),2).
    """
    pairs=list(itertools.combinations(range(spectra.shape[1]),2))
    if not pairs:raise ValueError('Spatial encoding requires at least two channels')
    expected=(spectra.shape[0],len(pairs),spectra.shape[2])
    if target_phase.shape!=expected:raise ValueError(f'TPD shape must be {expected}')
    phase=torch.stack([torch.angle(spectra[:,i]*spectra[:,j].conj()) for i,j in pairs],1)
    delta=target_phase[...,None]-phase
    return torch.stack([phase.cos(),phase.sin(),delta.sin(),delta.cos()],dim=-1)

def theoretical_phase(pair_distance_m,pair_relative_angle_rad,frequencies_hz,sound_speed):
    """Eq. (7), angle RELATIVE TO EACH PAIR axis, not an assumed global bearing.
    The original text leaves global-to-pair angle convention unresolved.
    """
    return 2*torch.pi/sound_speed*pair_distance_m[...,None]*pair_relative_angle_rad.cos()[...,None]*frequencies_hz

class MCFF(nn.Module):
    """Eq.(2)--(4). Paper specifies Conv2D/PReLU topology; widths/kernels are unspecified."""
    def __init__(self,transform,fusion):super().__init__();self.transform=transform;self.fusion=fusion
    def forward(self,z):
        # [B,M,K,T,N], feature-last to support caller-supplied modules.
        h=self.transform(z).mean(1,keepdim=True).expand(-1,z.shape[1],-1,-1,-1)
        return (self.fusion(torch.cat([z,h],-1))+z).mean(1)

class ConvMCFF(nn.Module):
    """Paper implementation paragraph: two Conv2D+PReLU T, one Conv2D+PReLU F.

    Width and kernel arguments are mandatory. They are reconstruction choices,
    not author-verified hyperparameters. Input/output are feature-last.
    """
    def __init__(self, feature_dim, transform_dim, hidden_dim, transform_kernels, fusion_kernel):
        super().__init__()
        if len(transform_kernels)!=2:raise ValueError('T requires exactly two convolution layers')
        kernels=[tuple(k) for k in transform_kernels]+[tuple(fusion_kernel)]
        if any(len(k)!=2 or any(v<=0 or v%2==0 for v in k) for k in kernels):
            raise ValueError('Explicit positive odd2D kernels required for this length convention')
        def conv(a,b,k):return nn.Conv2d(a,b,k,padding=tuple(v//2 for v in k))
        self.transform=nn.Sequential(conv(feature_dim,hidden_dim,kernels[0]),nn.PReLU(),
                                     conv(hidden_dim,transform_dim,kernels[1]),nn.PReLU())
        self.fusion=nn.Sequential(conv(feature_dim+transform_dim,feature_dim,kernels[2]),nn.PReLU())
    def forward(self,z):
        if z.ndim!=5:raise ValueError('Expected B,M,K,T,N')
        B,M,K,T,N=z.shape;x=z.permute(0,1,4,2,3).reshape(B*M,N,K,T)
        transformed=self.transform(x).reshape(B,M,-1,K,T)
        h=transformed.mean(1,keepdim=True).expand(-1,M,-1,-1,-1).reshape(B*M,-1,K,T)
        y=self.fusion(torch.cat([x,h],1))+x
        return y.reshape(B,M,N,K,T).mean(1).permute(0,2,3,1)

class SpatialConditioner(nn.Module):
    def __init__(self,gamma_projection,beta_projection):
        super().__init__();self.gamma_projection=gamma_projection;self.beta_projection=beta_projection
    def forward(self,audio_features,spatial_features):
        return self.gamma_projection(spatial_features)*audio_features+self.beta_projection(spatial_features)

def activity_aware_loss(estimate,reference,silent_mask,epsilon,alpha=.005):
    """Eq. (12)--(14). A supplied reference activity mask avoids inventing the silence rule."""
    if estimate.shape!=reference.shape or silent_mask.shape!=reference.shape:raise ValueError('aligned sample-level shapes required')
    if not silent_mask.any() or silent_mask.all():raise ValueError('Paper leaves empty-region aggregation unspecified')
    e=10*torch.log10(estimate[silent_mask].square().sum()+epsilon)
    s=-10*torch.log10(reference[~silent_mask].square().sum()/((estimate[~silent_mask]-reference[~silent_mask]).square().sum()+epsilon))
    return alpha*e+s
