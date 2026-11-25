"""Explicit waveform frontend and supervision for the EEND reconstruction.

Kaldi fbank defaults below are an implementation choice, not unpublished author
settings. Original recordings remain untouched. Downmixing applies only to this
mono diarizer and never enters the multichannel spatial manifest.
"""
from dataclasses import asdict, dataclass
import hashlib
import json
import torch
from evaluation.io import load_audio


def recording_seed(seed, dataset, session, recording):
    identity = json.dumps([seed, dataset, session, recording], ensure_ascii=False,
                          separators=(',', ':')).encode('utf-8')
    return int.from_bytes(hashlib.sha256(identity).digest()[:8], 'little')


@dataclass(frozen=True)
class FeatureConfig:
    sample_rate: int = 16000
    num_mel_bins: int = 23
    frame_length: float = 25.
    frame_shift: float = 10.
    dither: float = 0.
    snip_edges: bool = False
    window_type: str = 'hamming'
    preemphasis_coefficient: float = .97
    remove_dc_offset: bool = True
    low_freq: float = 20.
    high_freq: float = 0.
    use_power: bool = True
    use_log_fbank: bool = True
    use_energy: bool = False
    round_to_power_of_two: bool = True
    waveform_scale: float = 32768.
    downmix: str = 'mean'


def features(waveform, sample_rate, config=FeatureConfig()):
    from torchaudio.compliance.kaldi import fbank
    if sample_rate != config.sample_rate:
        raise ValueError('Sample rate mismatch; no implicit resampling')
    if waveform.ndim != 2 or waveform.shape[0] < round(sample_rate*.11):
        raise ValueError('Expected [samples,channels], at least 110 ms')
    if config.downmix != 'mean':
        raise ValueError('Paper recipe uses mean downmix; channel ablations need a separate profile')
    x = torch.as_tensor(waveform, dtype=torch.float32).mean(dim=1)[None]*config.waveform_scale
    kwargs = asdict(config)
    for k in ('sample_rate', 'waveform_scale', 'downmix'):
        kwargs.pop(k)
    return fbank(x, sample_frequency=sample_rate, **kwargs)


def targets(utterances, frames, offset=0., frame_shift=.01):
    # Label at the centre of each frame decision cell [t*hop, (t+1)*hop).
    centres = (torch.arange(frames)+.5)*frame_shift+offset
    speakers = sorted({str(u['speaker']) for u in utterances
                       if u['end'] > offset and u['start'] < offset+frames*frame_shift})
    y = torch.zeros(frames, len(speakers))
    slots = {speaker: i for i, speaker in enumerate(speakers)}
    turns = [u for u in utterances if str(u['speaker']) in slots and u['start'] < u['end']]
    if turns:
        # Left insertion at both boundaries preserves the half-open recording clock.
        boundaries = centres.new_tensor([[u['start'], u['end']] for u in turns])
        intervals = torch.searchsorted(centres, boundaries).tolist()
        for turn, (first, last) in zip(turns, intervals):
            y[first:last, slots[str(turn['speaker'])]] = 1
    keep = y.any(dim=0)
    return y[:, keep], [s for s, k in zip(speakers, keep) if k]


def chunk_shuffle(x, y, generator, chunk_frames=1000, probability=.5):
    """DIHARD team106 Sec. III-E: shuffle 10s chunks with p=.5.

    The last partial chunk stays intact and participates in the permutation.
    Features and targets always use the same frame indices.
    """
    if x.shape[0] != y.shape[0] or chunk_frames < 1:
        raise ValueError('Unaligned features/labels or invalid chunk size')
    if torch.rand((), generator=generator) >= probability:
        return x, y
    chunks = list(torch.arange(len(x)).split(chunk_frames))
    order = torch.randperm(len(chunks), generator=generator)
    indices = torch.cat([chunks[int(i)] for i in order])
    return x[indices], y[indices]


def training_crop(x, y, frames, generator, session):
    """Keep the uniform training draw when it has a reference for the speaker loss."""
    if frames < 1 or len(x) != len(y):
        raise ValueError(f'Invalid training frame alignment for {session}')
    drawn = int(torch.randint(len(y)-frames+1, (), generator=generator)) if len(y) > frames else 0
    start = drawn
    if not y[drawn:drawn+frames].any():
        activity = y.any(dim=1).long()
        if not activity.any():
            raise ValueError(f'No labeled speech in the entire training recording: {session}')
        prefix = torch.cat((activity.new_zeros(1), activity.cumsum(0)))
        candidates = (prefix[frames:] > prefix[:-frames]).nonzero(as_tuple=True)[0]
        # The next recording must see the exact RNG state of the original sampler.
        fallback = torch.Generator().set_state(generator.get_state())
        start = int(candidates[torch.randint(len(candidates), (), generator=fallback)])
    return x[start:start+frames], y[start:start+frames], drawn, start


def load_example(session, recording, config=FeatureConfig(), crop_seconds=None, generator=None):
    # UEM must cover the full training input; unannotated speech is not silence.
    import soundfile as sf
    duration = sf.info(recording['audio_paths'][0]).duration
    uem = session['uem']
    if len(uem) != 1 or uem[0][0] != 0 or uem[0][1] < duration-1/config.sample_rate:
        # Select only the single known annotated interval, never fill its gaps.
        if len(uem) != 1:
            raise ValueError('Disjoint UEM requires separate examples')
        start, end = uem[0]
    else:
        start, end = 0., duration
    if crop_seconds is not None and end-start > crop_seconds:
        start += float(torch.rand((), generator=generator))*(end-start-crop_seconds)
        start = round(start*config.sample_rate)/config.sample_rate
        end = start+crop_seconds
    waveform, rate = load_audio(recording, start, end)
    x = features(waveform, rate, config)
    y, speakers = targets(session['utterances'], len(x), start, config.frame_shift/1000)
    return x, y, speakers, start, end
