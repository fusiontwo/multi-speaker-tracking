"""Read-only LibriCSS playback-reference audit; never treats stems as microphones.

The externally supplied channel identities are explicit metadata. Their presence
does not establish sample alignment or a reference-microphone source-image target.
Cross-correlations below are development-only diagnostics, not alignment labels.
"""
from pathlib import Path
import json
import numpy as np
import soundfile as sf
from scipy.signal import correlate, correlation_lags
from evaluation.io import read_jsonl, write_jsonl, digest
from evaluation.intervals import by_speaker, activity_segments


def main():
    source = Path('docs/sources/lhotse/speaker_channels.json')
    mapping = json.loads(source.read_text())
    protocol = dict(split='dev', reference_microphone=0, max_lag_seconds=.25,
                    minimum_solo_seconds=1., maximum_probe_seconds=3.,
                    selection='first and last two disjoint solo intervals per speaker',
                    lag_sign='positive: raw channel 0 lags clean playback stem',
                    normalization='raw cross correlation / whole-window L2 norms',
                    purpose='diagnostic only; no fitted delay is applied to any signal')
    references, probes = [], []
    for session in read_jsonl('results/manifests/sessions.jsonl'):
        if session['dataset'] != 'libricss':
            continue
        name = session['session']
        raw = Path(session['recordings'][0]['audio_paths'][0])
        clean = raw.parents[1] / 'clean/each_spk.wav'
        ci, ri = sf.info(clean), sf.info(raw)
        speakers = {u['speaker'] for u in session['utterances']}
        if speakers != set(mapping[name]) or sorted(mapping[name].values()) != list(range(8)):
            raise ValueError(f'Incomplete or inconsistent published map: {name}')
        if (ci.channels, ci.samplerate, ri.channels, ri.samplerate) != (8, 16000, 7, 16000):
            raise ValueError(f'Unexpected waveform metadata: {name}')
        references.append(dict(dataset='libricss', session=name, split=session['split'],
            audio_path=str(clean), channels=8, sample_rate=ci.samplerate, frames=ci.frames,
            raw_frames=ri.frames, raw_minus_clean_frames=ri.frames-ci.frames,
            speaker_to_stem_channel=mapping[name], reference_type='clean playback source',
            reference_microphone_source_images=False, sample_alignment_verified=False,
            mapping_source='lhotse v1.29.0 recipe, courtesy Zhuo Chen',
            mapping_sha256=digest(source)))
        if session['split'] != 'dev':
            continue
        active = activity_segments(by_speaker(session['utterances'],session['uem']), session['uem'])
        for speaker in sorted(speakers):
            solo = [(a,b) for a,b,who in active if who=={speaker} and b-a>=1.]
            for a,b in dict.fromkeys(solo[:2]+solo[-2:]):
                a0, b0 = round(a*16000), round(min(b,a+3.,ci.duration,ri.duration)*16000)
                if b0-a0 < 16000:
                    continue
                x = sf.read(raw,start=a0,stop=b0,always_2d=True,dtype='float64')[0][:,0]
                y = sf.read(clean,start=a0,stop=b0,always_2d=True,dtype='float64')[0][:,mapping[name][speaker]]
                x -= x.mean(); y -= y.mean()
                denominator = np.linalg.norm(x)*np.linalg.norm(y)
                row = dict(dataset='libricss',session=name,speaker=speaker,split='dev',
                    start_sample=a0,end_sample=b0,sample_rate=16000,raw_channel=0,
                    clean_channel=mapping[name][speaker],raw_path=str(raw),clean_path=str(clean))
                if denominator <= 1e-12:
                    row.update(lag_samples=None,lag_seconds=None,peak_correlation=None,status='silent_window')
                else:
                    c = correlate(x,y,mode='full',method='fft')
                    lags = correlation_lags(len(x),len(y),mode='full')
                    keep = np.abs(lags)<=4000
                    k = np.argmax(np.abs(c[keep])); lag = int(lags[keep][k])
                    row.update(lag_samples=lag,lag_seconds=lag/16000,
                               peak_correlation=float(c[keep][k]/denominator),
                               status='search_boundary' if abs(lag)==4000 else 'measured')
                probes.append(row)
    write_jsonl('results/manifests/libricss_clean_references.jsonl',references)
    write_jsonl('results/metrics/libricss_clean_alignment_probe.jsonl',probes)
    grouped=[]
    for name in sorted({r['session'] for r in probes}):
        group=[r for r in probes if r['session']==name and r['status']=='measured']
        lags=np.array([r['lag_seconds'] for r in group])
        grouped.append(dict(session=name,windows=len(group),speakers=len({r['speaker'] for r in group}),
            lag_median_ms=float(np.median(lags)*1000),lag_min_ms=float(lags.min()*1000),
            lag_max_ms=float(lags.max()*1000),median_abs_correlation=float(np.median([abs(r['peak_correlation']) for r in group]))))
    report=dict(protocol=protocol,manifest_sessions=len(references),development_windows=len(probes),
        all_clean_files_one_second_shorter=all(r['raw_minus_clean_frames']==16000 for r in references),
        sessions=grouped,decision='Stem identities resolved; alignment and source-image convention remain unverified. No SI-SDR/SDR is computed from these diagnostics.')
    Path('results/metrics/libricss_clean_reference_audit.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    print(json.dumps(report,indent=2,allow_nan=False))


if __name__=='__main__':
    main()
