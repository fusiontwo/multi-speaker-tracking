"""Score all three recorded directional requests on the original, bound four-arm panel."""
from collections import Counter
import json
import math
from pathlib import Path
from statistics import mean
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from verify_endpoints import COR, digest, read


def winner(scores):
    assert len(scores) == 3 and all(math.isfinite(x) for x in scores)
    best = [i for i,x in enumerate(scores) if x == max(scores)]
    return best[0] if len(best) == 1 else None


def classified(outputs, by_power):
    return dict(all_correct=outputs == [0,1,2], third_correct=outputs[2] == 2,
                distinct_winners=len(set(outputs)) if None not in outputs else None,
                correct_by_power=[outputs[k] == k for k in by_power],
                loudest_choices=outputs.count(by_power[0]), ties=outputs.count(None))


def main():
    original = Path(read(HERE/'result.json')['receipt'])
    end = read(original)['endpoints']
    run = COR/read(COR/'status.json')['attempt']
    roster_path = COR/'preflight.json'
    roster = read(roster_path)['groups']['heldout']['rows']
    audit = read(HERE/'four-arm-readback.json')
    assert audit['roster_sha256'] == digest(roster_path) and len(roster) == 16
    assert [r['i'] for r in roster] == list(range(16,32))
    porder = [2,0,1]
    assert classified([0,1,2],porder)['correct_by_power'] == [True]*3
    fixed = classified([2,2,2],porder)
    assert fixed['correct_by_power'] == [True,False,False] and fixed['loudest_choices'] == 3 and not fixed['all_correct']
    assert not any(classified([1,2,0],porder)['correct_by_power'])
    assert winner([1.,2.,2.]) is None
    arms = {}
    for name,native in end.items():
        source = original if name == 'standard' else run/f'eval-{name}-heldout/done.json'
        assert digest(source) == audit['arms'][name]['measurement_sha256']
        receipt = read(source)
        assert receipt['weights_sha256'] == audit['arms'][name]['weights_sha256']
        scenes = []
        for row,meta in zip(receipt['rows'],roster,strict=True):
            assert row['dataset_index'] == meta['i'] and row['mix'] == meta['mix']
            assert len(set(meta['power'])) == 3
            power = sorted(range(3),key=meta['power'].__getitem__,reverse=True)
            outputs = []
            pair = []
            gains = []
            for request in range(3):
                cue = row['cues'][str(request)]
                assert cue['cue'] == meta['cue_hashes'][request] and len(cue['wave']) == 64
                for i in range(3):
                    assert math.isclose(cue['si_snr'][i]-row['baseline'][i],cue['si_snri'][i],abs_tol=1e-8)
                outputs.append(winner(cue['si_snr']))
                gains.append(cue['si_snri'][request])
                if request < 2:
                    pair.append(cue['si_snr'][request] > cue['si_snr'][1-request])
            null = winner(row['cues']['zero']['si_snr'])
            shuffled = [winner(row['cues']['shuffle'+str(i)]['si_snr']) for i in range(2)]
            q = min(range(2),key=meta['power'].__getitem__)
            scenes.append(dict(index=meta['i'], mixture=meta['mix'],power_order=power,selected=outputs,
                               zero=null,shuffled=shuffled,pair=pair,quiet_pair=q,requested_gain=gains,
                               **classified(outputs,power)))
        check = native['requested']
        assert sum(all(s['pair']) for s in scenes) == check['joint']
        assert sum(s['pair'][s['quiet_pair']] for s in scenes) == check['quiet']
        assert sum(s['selected'][s['quiet_pair']]==s['quiet_pair'] for s in scenes) == check['quiet_best3']
        report = dict(all_three=sum(s['all_correct'] for s in scenes),
                      third_requested_correct=sum(s['third_correct'] for s in scenes),
                      accuracy_counts_by_power=[sum(s['correct_by_power'][i] for s in scenes) for i in range(3)],
                      picks_loudest=sum(s['loudest_choices'] for s in scenes),
                      deviates_from_loudest=sum(x is not None and x!=s['power_order'][0]
                                                for s in scenes for x in s['selected']),
                      ties=sum(s['ties'] for s in scenes),
                      selected_distinct_counts=dict(Counter(str(s['distinct_winners']) for s in scenes)),
                      zero_selects_loudest=sum(s['zero']==s['power_order'][0] for s in scenes),
                      shuffle_picks_queried=sum(s['shuffled'][i]==i for s in scenes for i in range(2)),
                      third_mean_requested_gain_db=mean(s['requested_gain'][2] for s in scenes))
        assert report['picks_loudest']+report['deviates_from_loudest']+report['ties']==48
        arms[name]=dict(counts=report,measurements=digest(source),weights=receipt['weights_sha256'],scenes=scenes)
    result=dict(code=digest(Path(__file__)),registration=digest(HERE/'registration.md'),roster=digest(roster_path),
                verified_source=digest(HERE/'four-arm-readback.json'),scenes=16,requests_per_arm=48,arms=arms)
    dest=HERE/'three-requests.json'
    temp=dest.with_suffix('.pending')
    temp.write_text(json.dumps(result,indent=1,allow_nan=False)+'\n')
    temp.replace(dest)
    for arm,data in arms.items():
        print(arm,data['counts'])

if __name__ == '__main__':
    main()
