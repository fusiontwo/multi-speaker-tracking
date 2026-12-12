"""Cross-check both independent static LOCATA runs with the two organizer-provided VAD clocks."""
import json
from pathlib import Path

from verify_phase_static_roster import base, comparison, inputs, read, root, sha


def main():
    previous=inputs/'phase-static-tracked-geometry.json'
    organizer=inputs/'phase-locata-source-clock.json'
    proof=read(previous)
    clocks=read(organizer)
    corrected='dev/task2/recording3/benchmark2/audio_array_benchmark2.wav'
    pilot=root/'outputs/phase-locata-tracked-pilot/single-active-centroid-clock-source-vad-diagnostic.json'
    pilot_row,=read(pilot)['per_recording']
    output={}
    for r in proof['runs']:
        folder=root/'outputs'/r['name']
        old=folder/'single-active-centroid-clock-diagnostic.json'
        new=folder/'single-active-centroid-clock-source-vad-diagnostic.json'
        assert sha(old)==r['score_sha256'] and sha(folder/'recordings.json')==r['recordings_sha256']
        rows=[read(f)['per_recording'] for f in (old,new)]
        identities={c['recording'] for c in clocks['rows']}
        assert len(identities)==31 and all({x['source'] for x in rr}==identities for rr in rows)
        matched,=[x for x in rows[1] if x['source']==pilot_row['source']]
        assert matched==pilot_row
        stats={}
        for label,data in zip(('array','source'),rows,strict=True):
            reduced=[s for s in data if s['source']!=corrected]
            assert len(reduced)==30
            stats[label]={}
            for roster,subset in [('released_31',data),('without_corrected_30',reduced)]:
                score=comparison(subset)
                stats[label][roster]=dict(**score,evaluated_centers=sum(s['evaluated_centers'] for s in subset),
                                          delta_MAE=score['MAE']-7.44,delta_Acc10=score['Acc10']-86.96)
        assert stats['array']['released_31']['MAE']==r['averages']['external_vad_37_class_MAE_deg']
        output[r['name']]=dict(array_sha256=sha(old),source_sha256=sha(new),scores=stats)
    a,b=output.values()
    assert a['scores']==b['scores']
    result=dict(checked_runs=output,original_raw_inference_sha256=sha(previous),input_clock_proof_sha256=sha(organizer),
                pilot_sha256=sha(pilot),calculation_sha256=sha(base/'recipes/phasecoder_locata_diagnostic.py'),
                scope='One active source at a 250 ms center, valid optical trajectory, centroid of eight tracked microphones. '
                      'The 30-recording calculation excludes only the organizer-documented corrected recording. '
                      'It is a sensitivity check without evidence that this is the paper roster.')
    (inputs/'phase-locata-official-clock-scores.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(a['scores'],flush=True)


if __name__=='__main__':
    main()
