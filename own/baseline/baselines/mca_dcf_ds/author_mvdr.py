"""Unmodified seven-channel NOTSOFAR MVDR numerical functions.

This closes an implementation alternative, not the unavailable trained MC model.
Only a precomputed STFT is accepted; the upstream implicit 512-point frontend
is bypassed explicitly because MCA specifies a 1024-point frontend.
"""
import ast
from pathlib import Path
import numpy as np
from evaluation.io import digest

SOURCE=Path(__file__).resolve().parents[2]/'vendor/notsofar_challenge/css/css_with_conformer/utils/mvdr_util.py'


def original_functions():
    tree=ast.parse(SOURCE.read_text())
    functions=[node for node in tree.body if isinstance(node,ast.FunctionDef)]
    if {node.name for node in functions}!={'make_mvdr','make_wta','get_mask_scm','calc_bfcoeffs','get_bf'}:
        raise ValueError('Upstream MVDR changed; review compatibility')
    namespace={'np':np}
    # No function body or constant is edited. The unused librosa import is not
    # evaluated; return_stft=True and supplied mix_stft never call librosa.
    exec(compile(ast.Module(body=functions,type_ignores=[]),str(SOURCE),'exec'),namespace)
    return namespace


def beamform(stft, speech_masks, noise_masks):
    x,s,n=map(np.asarray,(stft,speech_masks,noise_masks))
    if (x.ndim!=3 or x.shape[0]!=7 or not np.iscomplexobj(x)
            or s.ndim!=3 or n.ndim!=3 or not s.shape[0] or not n.shape[0]
            or s.shape[1:]!=x.shape[1:] or n.shape[1:]!=x.shape[1:]):
        raise ValueError('Original7-channel C,F,T STFT and exactly aligned S/F/T masks required')
    for masks in (s,n):
        if not np.isfinite(masks).all() or np.any((masks<0)|(masks>1)):
            raise ValueError('Finite masks in [0,1] required')
    if not np.isfinite(x).all():raise ValueError('Nonfinite STFT')
    result=np.stack(original_functions()['make_mvdr'](s,n,mix_stft=x,return_stft=True))
    if result.shape!=(len(s),*x.shape[1:]) or not np.isfinite(result).all():
        raise FloatingPointError('Original MVDR returned invalid output; no silent fallback')
    return result,dict(source=str(SOURCE),source_sha256=digest(SOURCE),
        channels=7,reference_channel=0,numerical_functions_modified=False,
        window_alignment='Exact input shape required; upstream silent min-length truncation prevented',
        covariance='Original unnormalized WTA-weighted SCM,1e-15 identity floor',
        denominator='Original trace; extra1e-15 only at frequency0, retained literally',
        limitation='Cited NOTSOFAR implementation; exact unpublished MCA beamformer configuration unconfirmed')
