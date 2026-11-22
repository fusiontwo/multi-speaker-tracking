"""Independent integer-event audit of source reuse and label concurrency."""
from collections import Counter,defaultdict
from pathlib import Path
import json
from evaluation.io import digest,read_jsonl,write_jsonl


def main():
    root=Path('results/metrics/mca_adaptation_synthesis')
    histogram=Counter();selected_samples=0;rounding_cases=[];hashes={}
    for folder in sorted(root.glob('*/[0-9]*')):
        pool=read_jsonl(folder/'selected_segments.jsonl')
        lengths={r['segment_id']:r['end_sample']-r['start_sample'] for r in pool}
        selected_samples+=sum(lengths.values())
        measured=read_jsonl(folder/'rendered.jsonl')
        recipes=read_jsonl(folder/'recipes.jsonl')
        for recipe,m in zip(recipes,measured,strict=True):
            events=defaultdict(Counter)
            for e in recipe['events']:
                events[e['offset_sample']][e['speaker_id']]+=1
                events[e['offset_sample']+lengths[e['segment_id']]][e['speaker_id']]-=1
            events[0];events[recipe['length_samples']]
            times=sorted(events);active=Counter();local=Counter()
            for start,end in zip(times,times[1:]):
                active.update(events[start])
                n=sum(value>0 for value in active.values());local[n]+=end-start
                if n>2:
                    rounding_cases.append(dict(split=folder.parent.name,recording_index=folder.name,
                        mixture_id=recipe['mixture_id'],start_sample=start,end_sample=end,concurrent_labels=n))
            assert {str(k):v for k,v in local.items() if v}=={k:v for k,v in m['label_concurrency_samples'].items() if v}
            assert sum(local.values())==recipe['length_samples']
            histogram.update(local)
        for p in [folder/'selected_segments.jsonl',folder/'rendered.jsonl',folder/'recipes.jsonl']:
            hashes[str(p)]=digest(p)
    result=dict(unique_selected_source_segment_samples=selected_samples,
        unique_selected_source_segment_seconds=selected_samples/16000,
        generated_samples_per_channel=sum(histogram.values()),
        generated_seconds=sum(histogram.values())/16000,
        label_concurrency_samples={str(k):v for k,v in sorted(histogram.items()) if v},
        label_silence_fraction=histogram[0]/sum(histogram.values()),
        nominal_two_label_limit_exceeded_samples=sum(v for k,v in histogram.items() if k>2),
        exceeding_intervals=len(rounding_cases),maximum_exceeding_interval_samples=max((r['end_sample']-r['start_sample'] for r in rounding_cases),default=0),
        limitation='These are pseudo-label event statistics, not measured acoustic silence or GT speaker counts. Original JSALT float offsets are truncated to integer samples exactly as in the cited mixer; tiny limit violations are preserved, not silently shifted.',
        source_hashes=hashes,generator_sha256=digest(__file__))
    write_jsonl(root/'integer_timing_limit_cases.jsonl',rounding_cases)
    (root/'source_reuse_audit.json').write_text(json.dumps(result,indent=2))
    print(json.dumps({k:v for k,v in result.items() if k!='source_hashes'},indent=2))


if __name__=='__main__':main()
