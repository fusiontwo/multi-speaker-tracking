"""Count labeled directions a single PhaseCoder azimuth can cover on every tracked overlap."""
from collections import Counter
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
from statistics import mean
from urllib.request import urlopen
import numpy as np

base=Path(__file__).resolve().parents[1]
root=(base/'.artifacts').resolve()
author='https://israelcohen.com/wp-content/uploads/2025/06/DNN-Based_Geometry-Invariant_DOA_Estimation_With_Microphone_Positional_Encoding_and_Complexity_Gradual_Training-1.pdf'
author_sha='a755c1d55eb868ec69c505437a084fd8e50334fc5d5e753d0ced8f3a67fafb98'


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def maximum_covered(angles):
    # A maximal 20-degree arc can start at an observed source direction.
    clockwise=np.mod(angles[None,:]-angles[:,None],360.0)
    return int(np.count_nonzero(clockwise<=20.0,axis=1).max())


def min_mean_error(angles):
    # The circular L1 loss is piecewise linear with breakpoints at targets and their antipodes.
    candidates=np.concatenate([angles,angles+180.])
    errors=np.abs((angles[None,:]-candidates[:,None]+180.)%360.-180.)
    return float(errors.mean(axis=1).min())


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--acquire',action='store_true',help='Fetch the coauthor PDF and render its two audited tables.')
    args=parser.parse_args()
    assert maximum_covered(np.array([175.,-175.,-160.]))==2
    assert maximum_covered(np.array([-10.,10.]))==2
    assert maximum_covered(np.array([-10.,10.001]))==1
    assert maximum_covered(np.array([1.,1.,1.]))==3
    assert min_mean_error(np.array([175.,-175.]))==5.
    assert min_mean_error(np.array([-10.,10.]))==10.
    assert min_mean_error(np.array([-90.,90.]))==90.
    folder=root/'outputs/phase-locata-tracked'
    earlier=folder/'challenge-clock-window-angles.npz'
    extended=folder/'challenge-clock-all-source-angles.npz'
    prior=json.loads((base/'evidence/inputs/phase-organizer-window-errors.json').read_bytes())
    assert sha(earlier)==prior['trace_sha256']
    rows=json.loads((folder/'recordings.json').read_bytes())
    assert len(rows)==len(prior['recordings'])==31
    totals=Counter()
    recordings=[]
    with np.load(earlier,allow_pickle=False) as old,np.load(extended,allow_pickle=False) as new:
        for key in old.files:
            assert np.array_equal(new[key],old[key],equal_nan=True)
        for i,(row,proof) in enumerate(zip(rows,prior['recordings'],strict=True)):
            assert row['source']==proof['source'] and sha(folder/row['output'])==proof['probabilities_sha256']
            angles,activity=new[f'source_angles_{i}'],new[f'source_activity_{i}'].astype(bool)
            valid=new[f'tracker_ok_{i}']
            counts=activity.sum(0)
            assert np.array_equal(counts,new[f'activity_count_{i}'])
            overlap=valid&(counts>1)
            assert (np.count_nonzero(overlap),np.count_nonzero(valid&(counts==1)))==(proof['overlap_in_range'],proof['single_active'])
            hist=Counter()
            for frame in np.flatnonzero(overlap):
                target=angles[activity[:,frame],frame]
                assert np.isfinite(target).all()
                cover=maximum_covered(target)
                hist['overlap_windows']+=1
                hist['active_directions_in_overlap']+=len(target)
                hist['excess_over_single_output_slot']+=len(target)-1
                hist['windows_requiring_distinct_directions_at_10deg']+=int(cover<len(target))
                hist['minimum_uncovered_even_if_one_angle_reused']+=len(target)-cover
                hist['minimum_mean_error_above_10deg']+=int(min_mean_error(target)>10.)
            totals.update(hist)
            only=valid&(counts==1)
            pred=new[f'external_pred_{i}'][only]
            ref=(angles*activity)[:,only].sum(0)
            errors=np.abs((pred-ref+180.)%360.-180.)
            np.testing.assert_allclose(errors,new[f'external_err_{i}'],atol=1e-10,rtol=0)
            recordings.append(dict(recording=row['source'],raw_sha256=proof['raw_sha256'],counts=dict(hist),
                single_active_windows=len(errors),single_active_error_sum=float(errors.sum()),
                single_active_correct=int((errors<=10.).sum())))
    aggregation={}
    for split in ('dev','eval'):
        group=[r for r in recordings if r['recording'].startswith(split+'/')]
        active=[r for r in group if r['single_active_windows']]
        frames=sum(r['single_active_windows'] for r in active)
        def score(row):
            n=row['single_active_windows']
            return (row['single_active_error_sum']/n,100*row['single_active_correct']/n)
        aggregation[split]=dict(recordings=len(group),eligible_recordings=len(active),eligible_frames=frames,
            pooled=[sum(r['single_active_error_sum'] for r in active)/frames,100*sum(r['single_active_correct'] for r in active)/frames],
            per_recording=[mean(xs) for xs in zip(*(score(r) for r in active))])
    aggregation['equal_split_average']={mode:[mean(xs) for xs in zip(aggregation['dev'][mode],aggregation['eval'][mode])]
                                       for mode in ('pooled','per_recording')}
    pdf=root/'docs/gi-doaenet-authors-final.pdf'
    if args.acquire and not pdf.exists():
        with urlopen(author,timeout=60) as response:
            raw=response.read()
        assert hashlib.sha256(raw).hexdigest()==author_sha
        pdf.write_bytes(raw)
    assert sha(pdf)==author_sha
    if args.acquire:
        for page,name,left,width,height in [(9,'iv',70,688,580),(10,'v',75,1360,750)]:
            path=root/f'docs/gi-doaenet-author-table-{name}'
            subprocess.run(['pdftoppm','-f',str(page),'-l',str(page),'-singlefile','-r','180','-x',str(left),
                            '-y','115','-W',str(width),'-H',str(height),'-png',pdf,path],check=True)
    text=subprocess.check_output(['pdftotext','-raw',pdf,'-'],text=True)
    assert 'number of active speakers was\nobtained from the VAD' in text
    receipt=dict(organizer_trace_sha256=sha(earlier),extended_trace_sha256=sha(extended),
        predecessor_pdf=author,predecessor_sha256=sha(pdf),
        tables={n:sha(root/f'docs/gi-doaenet-author-table-{n}.png') for n in ('iv','v')},
        predecessor='Table IV uses the 12-channel NAO. Table V PM row supplies all six comparator values cited in PhaseCoder Table 1.',
        comparator_cells=dict(LOCATA=[7.82,82.48],RSL_dev=[4.38,98.35],RSL_eval=[9.17,85.96]),
        recordings=recordings,totals=dict(totals),single_active_reduction=aggregation,
        scope='Cardinality and angular-coverage bounds on 31 organizer recordings. No published PhaseCoder score or mask inferred.')
    (base/'evidence/inputs/phase-locata-overlap-targets.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(dict(totals))


if __name__=='__main__':
    main()
