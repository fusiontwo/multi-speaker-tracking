"""Observe the actual analysis and synthesis transforms during one native extraction."""
from contextlib import contextmanager
from unittest.mock import patch

import torch


@contextmanager
def observe_transforms(snap):
    forward, inverse = torch.stft, torch.istft
    analysis_seen = False
    synthesis_seen = False

    def analysis(wave, *args, **kwargs):
        nonlocal analysis_seen
        if analysis_seen:
            # The native training loss runs additional STFTs after reconstruction.
            return forward(wave, *args, **kwargs)
        analysis_seen = True
        snap('stft_wave_input', wave)
        snap('stft_window', kwargs['window'])
        spectrum = forward(wave, *args, **kwargs)
        snap('stft_output', spectrum)
        return spectrum

    def synthesis(spectrum, *args, **kwargs):
        nonlocal synthesis_seen
        if not analysis_seen or synthesis_seen:
            raise ValueError('Unexpected transform order in the extraction network')
        synthesis_seen = True
        snap('istft_spectrum_input', torch.view_as_real(spectrum))
        snap('istft_window', kwargs['window'])
        wave = inverse(spectrum, *args, **kwargs)
        snap('istft_wave_output', wave)
        return wave

    with patch.object(torch, 'stft', analysis), patch.object(torch, 'istft', synthesis):
        yield
    if not synthesis_seen:
        raise ValueError('Missing native waveform reconstruction')
