"""Small CPU control. One real meeting, two microphones, saved predictions, original labels."""
from itertools import permutations
from pathlib import Path
from statistics import fmean
import sys

from lhotse import CutSet

from asr import cp, mask_loader, mask_test, saved_pair
from common import ART, BASE, OUT, QA_CUTS, jsonl, read, write

sys.path.insert(0, str(BASE/'tools'))
from dixtral_rouge import f1

MEETING = 'MTG_32000'


def main():
    refs = read(ART/'data/nsf-qa/qa_annotations/summaries/eval'/f'{MEETING}_summaries.json')['speaker_summaries']
    preds = [r for r in jsonl(OUT/'dixtral-summary-complete/predictions.jsonl') if MEETING in r['cut']]
    by_key = {(r['cut'],r['speaker']):r for r in preds}
    cuts = sorted({r['cut'] for r in preds})
    speakers = sorted(refs)
    assert len(by_key)==len(preds)==2*len(speakers)==8
    devices,scores = [],{}
    loader = mask_loader()
    for cut in CutSet.from_file(QA_CUTS):
        if cut.id not in cuts:
            continue
        # The QA manifest has timing/speaker supervision only. No generation is invoked.
        assert all(s.text is None for s in cut.supervisions)
        source = Path(cut.recording.sources[0].source).parent.parent/'gt_transcription.json'
        turns = [(r['speaker_id'],round(float(r['start_time'])*16000),round(float(r['end_time'])*16000))
                 for r in read(source)]
        masks = mask_test(cut,turns,loader)
        assert len({m['stno_sha256'] for m in masks.values()})==len(speakers)
        matrix = []
        for s in speakers:
            row = by_key[cut.id,s]
            assert row['refs']==refs[s]
            vals = [max(f1(row['generated'],g) for g in refs[t]) for t in speakers]
            assert max(f1(row['generated'],g) for g in reversed(refs[s])) == vals[speakers.index(s)]
            matrix.append(vals)
        diag = [matrix[i][i] for i in range(len(speakers))]
        scores[cut.id]=diag
        devices.append(dict(cut=cut.id, mask_edge_differences=sum(r['different_edge_frames'] for r in masks.values()),
                            mask_order_changed_frames=0, speaker_f1=diag, mean_f1_pct=100*fmean(diag),
                            best_permutation_pct=max(100*fmean(row[j] for row,j in zip(matrix,perm))
                                                     for perm in permutations(range(len(speakers)))),
                            cyclic_shift_pct=100*fmean(row[(i+1)%len(matrix)] for i,row in enumerate(matrix))))
    # Use receipt-selected ASR output, one real recording of the same meeting.
    folder=OUT/'dixtral-asr-torch210-nsf-primary'
    group=read(folder/'score.json')['groups'][0]
    d,=(folder/group['attempt']).rglob('wer/sdm_MTG_32000_sc_meetup_0')
    ref,hyp=saved_pair(d)
    a=cp(ref,hyp)
    rename=dict(zip(speakers,speakers[1:]+speakers[:1]))
    b=cp(ref,[dict(r,speaker=rename[r['speaker']]) for r in reversed(hyp)])
    assert (a.errors,a.length)==(b.errors,b.length)==(314,1431)
    assert len(devices)==2
    out=dict(meeting=MEETING,speaker_order=speakers,devices=devices,
             cp_errors_original_and_renamed=[a.errors,b.errors],cp_length=a.length,
             best_mic_per_meeting_pct=max(d['mean_f1_pct'] for d in devices),
             best_mic_per_speaker_pct=100*fmean(map(max,zip(*scores.values()))))
    write('control-result.json',out)
    print(f"{MEETING}: {a.errors}/{a.length} cp errors, best meeting mic {out['best_mic_per_meeting_pct']:.3f}, "
          f"best mic per speaker {out['best_mic_per_speaker_pct']:.3f}")


if __name__=='__main__':
    main()
