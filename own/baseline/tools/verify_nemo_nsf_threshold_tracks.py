"""Trace the 0.32 s headset count discrepancy through every released output stream and RTTM track."""
import argparse
from collections import Counter
import hashlib
import io
import json
from pathlib import Path
import subprocess

import torch
from nemo.collections.asr.parts.utils.diarization_utils import get_num_of_spk_from_labels
from nemo.collections.asr.parts.utils.speaker_utils import rttm_to_labels
from pyannote.core import Segment,Timeline
from pyannote.database.util import load_rttm
from pyannote.metrics.diarization import DiarizationErrorRate

base=Path(__file__).resolve().parents[1]
root=(base/'.artifacts').resolve()
inputs=base/'evidence/inputs'


def read(p):
    return json.loads(p.read_bytes())


def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def main(pilot):
    name='nemo-nsf-mhm-0.32'
    directory=root/'outputs'/name
    pair_proof=read(inputs/'nemo-nsf-headset-pair-counts.json')
    original=read(inputs/(name+'-native-score.json'))
    pairs=read(inputs/'nemo-nsf-mhm-protocol.json')['rows']
    sessions={Path(r['audio_filepath']).stem:r for r in map(json.loads,(directory/'audio.jsonl').read_text().splitlines())}
    packed=directory/'predictions.pt.zst'
    receipt=read(directory/'predictions.pt.sha256.json')
    assert sha(packed)==receipt['compressed_sha256']
    binary=subprocess.check_output(['zstd','-dqc','--',packed])
    assert hashlib.sha256(binary).hexdigest()==receipt['original_sha256']==original['predictions_sha256']
    saved=torch.load(io.BytesIO(binary),map_location='cpu',weights_only=True)
    del binary
    pred=dict(zip(saved['metadata']['recording_ids'],saved['predictions'],strict=True))
    assert pred.keys()==sessions.keys() and len(pred)==160
    log=root/'logs'/(name+'.log')
    assert sha(log)==original['raw_inference_log_sha256']
    assert "'onset': 0.5, 'offset': 0.5, 'pad_onset': 0.0, 'pad_offset': 0.0, 'min_duration_on': 0.0, 'min_duration_off': 0.0" in log.read_text()
    rows=[]
    compared=[]
    for pair in pairs[:1] if pilot else pairs:
        streams=[]
        for uid in pair['sessions']:
            m=sessions[uid]
            ref=Path(m['rttm_filepath'])
            hyp=directory/'rttm'/(uid+'.rttm')
            pcm=Path(m['audio_filepath'])
            assert sha(pcm)==pair['mix_sha256'] and sha(ref) in pair['references']
            raw=pred[uid].squeeze(0)
            assert raw.ndim==2 and raw.shape[1]==8 and torch.isfinite(raw).all()
            streams.append(raw)
            ref_count=get_num_of_spk_from_labels(rttm_to_labels(str(ref)))
            hyp_count=get_num_of_spk_from_labels(rttm_to_labels(str(hyp)))
            tracks={int(line.split()[7].removeprefix('speaker_')) for line in hyp.read_text().splitlines() if line.strip()}
            peaks=raw.amax(dim=0).float()
            active=(raw>.5).sum(dim=0)
            crossed=set(torch.where(active>0)[0].tolist())
            assert len(tracks)==hyp_count
            extra=[]
            if hyp_count>ref_count:
                region=Timeline([Segment(m['offset'],m['offset']+m['duration'])])
                ref_annotation=load_rttm(ref)[uid]
                hyp_annotation=load_rttm(hyp)[uid]
                mapped=DiarizationErrorRate().optimal_mapping(ref_annotation,hyp_annotation,uem=region)
                speech=ref_annotation.get_timeline().support().crop(region)
                for label in sorted(set(hyp_annotation.labels())-mapped.keys()):
                    timeline=hyp_annotation.label_timeline(label).support().crop(region)
                    covered=timeline.crop(speech).duration()
                    duration=timeline.duration()
                    extra.append(dict(label=label,duration_seconds=duration,annotated_speech_seconds=covered,
                                      non_speech_seconds=duration-covered,
                                      peak_probability=float(peaks[int(label.removeprefix('speaker_'))])))
                assert len(extra)==hyp_count-ref_count
            rows.append(dict(session=uid,meeting=pair['meeting'],source_sha256=pair['mix_sha256'],reference_sha256=sha(ref),
                             hypothesis_sha256=sha(hyp),reference_count=ref_count,rttm_count=hyp_count,
                             frames=raw.shape[0],peak_by_stream=peaks.tolist(),above_onset_by_stream=active.tolist(),
                             frames_equal_onset=(raw==.5).sum(dim=0).tolist(),crossed_streams=sorted(crossed),
                             rttm_streams=sorted(tracks),discarded_after_onset=sorted(crossed-tracks),
                             included_without_onset=sorted(tracks-crossed),extra_tracks=extra))
        a,b=streams
        assert a.shape==b.shape
        compared.append(dict(meeting=pair['meeting'],shape=list(a.shape),different_values=int((a!=b).sum()),
                             max_difference=float((a.float()-b.float()).abs().max())))
    counts=Counter(r['rttm_count']-r['reference_count'] for r in rows)
    crossings=Counter(len(r['crossed_streams'])-r['reference_count'] for r in rows)
    if not pilot:
        score=read(directory/'score.json')
        assert counts[0]/len(rows)*100==score['SCA_percent']
        assert sum(abs(k)*v for k,v in counts.items())/len(rows)==score['speaker_count_MAE']
    surplus=[v for r in rows for v in r['extra_tracks']]
    report=dict(native_scores_sha256=sha(inputs/(name+'-native-score.json')),
                predictions_sha256=receipt['original_sha256'],onset=.5,offset=.5,meetings=len(compared),sessions=len(rows),
                streams=len(rows)*8,identical_posterior_pairs=sum(r['different_values']==0 for r in compared),
                posteriors_compared=sum(r['shape'][0]*r['shape'][1] for r in compared),
                threshold_correct=crossings[0],rttm_correct=counts[0],threshold_count_errors=dict(crossings),
                rttm_count_errors=dict(counts),streams_removed=sum(len(r['discarded_after_onset']) for r in rows),
                streams_added=sum(len(r['included_without_onset']) for r in rows),
                extra_tracks=len(surplus),extra_tracks_entirely_in_non_speech=sum(x['annotated_speech_seconds']==0 for x in surplus),
                extra_track_seconds=sum(x['duration_seconds'] for x in surplus),
                extra_track_annotated_speech_seconds=sum(x['annotated_speech_seconds'] for x in surplus),
                published=pair_proof['targets']['0.32'],pairs=compared,rows=rows)
    out=inputs/('nemo-nsf-mhm-0.32-threshold-tracks'+('-pilot' if pilot else '')+'.json')
    out.write_text(json.dumps(report,indent=2)+'\n')
    print({k:v for k,v in report.items() if k not in ('rows','pairs','published')})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pilot',action='store_true')
    torch.set_num_threads(1)
    main(p.parse_args().pilot)
